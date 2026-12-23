
"""
Decision-path explanations for GRANDE with n_estimators=1 (a single GradTree),
with axis-aligned conditions expressed in the RAW input feature space.

    from explain_gradtree import fit_explainer_support, explain_gradtree_path

    fit_explainer_support(model, X_train)
    res = explain_gradtree_path(model, X_test.iloc[[0]], return_dataframe=True)
    print(res["rule"])        # "age > 39.5 AND oh_b <= 0.5 AND income > 17560"
"""

import numpy as np
import pandas as pd
import warnings
import torch
import torch.nn.functional as F

__all__ = [
    "fit_explainer_support",
    "resolve_binary_decoding",
    "explain_gradtree_path",
]


# --------------------------------------------------------------------------- #
# 1. column support (the observed values each threshold is anchored to)
# --------------------------------------------------------------------------- #
def fit_explainer_support(model, X_train_raw, max_unique=20000):
    """
    Cache the sorted unique pre-normalizer values of every encoded column.

    Call once after fitting:  fit_explainer_support(model, X_train)

    Thresholds are placed between adjacent observed values, so this defines the
    grid they snap to. Recovering the pre-normalizer values by transform ->
    inverse_transform is exact ON THE SUPPORT ITSELF (training values are knots of
    the QT interpolation), which is all that is needed here -- unlike for an
    individual record's value, where the round-trip is unsafe (design note 3).
    """
    X_norm = np.asarray(model.preprocess(X_train_raw.copy()), dtype=np.float32)
    normalizer = getattr(model, "normalizer", None)
    X_enc = (normalizer.inverse_transform(X_norm) if normalizer is not None
             else X_norm.astype(np.float64))

    support = []
    for j in range(X_enc.shape[1]):
        u = np.unique(X_enc[:, j])
        u = u[np.isfinite(u)]
        if u.size > max_unique:  # subsample very high-cardinality columns
            u = u[np.linspace(0, u.size - 1, max_unique).astype(int)]
        support.append(u)

    model._explainer_support = support
    return support


def _forward_normalize_column(model, col_idx, raw_values):
    """Apply the fitted normalizer to one column's values (vectorized)."""
    raw_values = np.asarray(raw_values, dtype=np.float32).reshape(-1)
    normalizer = getattr(model, "normalizer", None)
    if normalizer is None:
        return raw_values.astype(np.float64)

    if hasattr(normalizer, "quantiles_"):  # QuantileTransformer
        n_cols = normalizer.quantiles_.shape[1]
        dummy = np.zeros((raw_values.size, n_cols), dtype=np.float32)
        dummy[:, col_idx] = raw_values
        return normalizer.transform(dummy)[:, col_idx].astype(np.float64)

    if hasattr(normalizer, "_median") and hasattr(normalizer, "_factors"):
        # RobustScaleSmoothClipTransform, linear part only.
        # NOTE: if your version applies a smooth clip after scaling, replicate it
        # here so this forward map matches preprocess() exactly.
        med = normalizer._median[col_idx]
        fac = normalizer._factors[col_idx]
        return fac * (raw_values.astype(np.float64) - med)

    n_cols = len(getattr(model, "column_names_dataframe", []))
    dummy = np.zeros((raw_values.size, n_cols), dtype=np.float32)
    dummy[:, col_idx] = raw_values
    return normalizer.transform(dummy)[:, col_idx].astype(np.float64)


# --------------------------------------------------------------------------- #
# 2. locating the split boundary in raw space
# --------------------------------------------------------------------------- #
def _raw_boundary(model, col_idx, tau_norm, x_value=None):
    """
    Find where `x_norm <= tau_norm` flips, by scanning the observed values.

    x_value : raw (encoded-space) value of the record being explained. Spliced into
        the support so the bracket is guaranteed to separate this record -- see
        design note 2; omitting it is a correctness bug, not an optimisation.

    Returns {status, lo, hi}:
        'ok'           -> flip lies between observed values lo and hi
        'always_true'  -> never flips; threshold sits above every value: (max, +inf)
        'always_false' -> never flips; threshold sits below every value: (-inf, min)

    The trivial cases still carry a valid open bracket, so they yield a real
    threshold (e.g. 'x <= 1.5' for a 0/1 column) rather than no answer.
    """
    support = getattr(model, "_explainer_support", None)
    if support is None:
        raise RuntimeError(
            "Explainer support not fitted. Call fit_explainer_support(model, X_train) "
            "once after fitting, or pass X_train_raw= to explain_gradtree_path()."
        )
    vals = support[col_idx]

    if x_value is not None and np.isfinite(x_value):
        vals = np.unique(np.append(vals, float(x_value)))

    if vals.size == 0:
        return {"status": "always_false", "lo": None, "hi": None}

    dec = _forward_normalize_column(model, col_idx, vals) <= tau_norm

    if dec.all():
        return {"status": "always_true", "lo": float(vals[-1]), "hi": np.inf}
    if not dec.any():
        return {"status": "always_false", "lo": -np.inf, "hi": float(vals[0])}

    k = int(np.argmax(~dec))  # monotone => first violation is the flip point
    return {"status": "ok", "lo": float(vals[k - 1]), "hi": float(vals[k])}


def _pad_open_bracket(lo, hi):
    """
    Close a half-infinite bracket so trivial splits get a concrete threshold.
    Pads by half a unit of the column's own scale (min 0.5), landing on the
    natural 1.5 for 0/1 columns and staying sensible for continuous ones.
    """
    if np.isinf(hi):                       # (lo, +inf) -> always_true
        pad = max(0.5, abs(lo) * 0.05)
        return lo, lo + 2 * pad
    if np.isinf(lo):                       # (-inf, hi) -> always_false
        pad = max(0.5, abs(hi) * 0.05)
        return hi - 2 * pad, hi
    return lo, hi


def _format_threshold(lo, hi):
    """
    A readable threshold strictly inside (lo, hi): the fewest decimals that still
    separate the bounds. Adapts to the data -- (39, 40) -> 39.5, (0, 1) -> 0.5,
    (0.001, 0.002) -> 0.0015, and full precision when the gap demands it.
    """
    lo, hi = _pad_open_bracket(lo, hi)
    mid = 0.5 * (lo + hi)
    margin = 0.01 * (hi - lo)
    for decimals in range(0, 7):
        cand = round(mid, decimals)
        if cand == 0.0:
            cand = 0.0   # normalise -0.0, which round(-0.5, 0) returns
        # Require a real margin from both bounds. A bare `lo < cand < hi` is not
        # enough: against a noise-contaminated bound like 1.18e-13, rounding to 0.0
        # passes that test yet compares equal to the record's own 0.0, making
        # 'x > 0' false for the very record the threshold must separate.
        if lo + margin <= cand <= hi - margin:
            return cand
    return mid


# --------------------------------------------------------------------------- #
# 3. encoded space -> original space (undoing ce.OrdinalEncoder)
# --------------------------------------------------------------------------- #
def _ordinal_inverse_maps(model):
    """{column: {code -> original value}} read from the fitted ce.OrdinalEncoder."""
    cached = getattr(model, "_ordinal_inverse_maps_cache", None)
    if cached is not None:
        return cached

    maps = {}
    enc = getattr(model, "encoder_ordinal", None)
    if enc is not None and getattr(enc, "mapping", None):
        for entry in enc.mapping:
            inv = {}
            for original, code in entry["mapping"].items():
                if pd.isna(original):
                    continue
                try:
                    code_f = float(code)
                except (TypeError, ValueError):
                    continue
                if code_f <= 0:      # ce reserves -1 unknown / -2 NaN
                    continue
                inv[code_f] = original
            if inv:
                maps[entry["col"]] = inv

    model._ordinal_inverse_maps_cache = maps
    return maps


def resolve_binary_decoding(model, binary_feature_columns, X_train_raw=None,
                            verbose=None):
    """
    Declare your 0/1 one-hot columns explicitly, when the fitted ce.OrdinalEncoder
    cannot be found automatically (e.g. it lives under a different attribute).

    Symptom this fixes: reported values are 1.0/2.0 where the true inputs are
    0.0/1.0.

    This LEARNS the mapping by comparing encoded against raw values -- it does not
    subtract 1, which would silently invert any column ce numbered in reverse (see
    design note 4). The learned map is stored on the model and applied
    automatically by explain_gradtree_path; the return value is for inspection
    only, you never apply it yourself.

    binary_feature_columns : column names, or positional indices into
        model.column_names_dataframe.
    X_train_raw : raw training frame, needed to learn the mapping.
    verbose : print the learned mapping. None (default) uses
        model._explainer_verbose, else True. Warnings about columns that could NOT
        be mapped are always raised -- those you want to hear about.
    """
    names = list(getattr(model, "column_names_dataframe", []))
    cols = [names[c] if isinstance(c, (int, np.integer)) else c
            for c in binary_feature_columns]

    maps = dict(_ordinal_inverse_maps(model))

    if X_train_raw is None:
        missing = [c for c in cols if c not in maps]
        if missing:
            raise ValueError(
                f"No encoder mapping found for {missing} and X_train_raw was not "
                f"provided. Pass X_train_raw= so the true mapping can be learned "
                f"from data (a blind '-1.0' would invert some columns)."
            )
        model._ordinal_inverse_maps_cache = maps
        return maps

    X_norm = np.asarray(model.preprocess(X_train_raw.copy()), dtype=np.float32)
    normalizer = getattr(model, "normalizer", None)
    X_enc = (normalizer.inverse_transform(X_norm) if normalizer is not None
             else X_norm.astype(np.float64))

    show = (getattr(model, "_explainer_verbose", True) if verbose is None else verbose)

    for col in cols:
        if col not in names:
            warnings.warn(f"'{col}' not in encoded columns; skipping.")
            continue
        if col not in X_train_raw.columns:
            warnings.warn(
                f"'{col}' has no matching raw column (renamed during "
                f"preprocessing?); cannot learn its mapping."
            )
            continue

        enc_vals = X_enc[:, names.index(col)]
        raw_vals = np.asarray(X_train_raw[col], dtype=np.float64)

        inv = {}
        for code in np.unique(enc_vals):
            if not np.isfinite(code):
                continue
            originals = np.unique(raw_vals[np.abs(enc_vals - code) < 1e-6])
            if originals.size != 1:
                warnings.warn(
                    f"'{col}': encoded value {code} maps to multiple raw values "
                    f"{originals}; not a clean binary encoding, skipping column."
                )
                inv = {}
                break
            inv[float(code)] = float(originals[0])

        if inv:
            maps[col] = inv
            if show:
                identity = all(abs(k - v) < 1e-9 for k, v in inv.items())
                print(f"[explain] {col}: learned code->raw {inv}  "
                      f"({'identity' if identity else 'shifted/reversed'})")

    model._ordinal_inverse_maps_cache = maps
    return maps


def _decode_value(model, col_name, value):
    """Encoded value -> original category. Continuous columns pass through."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return value
    inv = _ordinal_inverse_maps(model).get(col_name)
    if not inv:
        return value
    codes = np.fromiter(inv.keys(), dtype=np.float64)
    nearest = codes[int(np.argmin(np.abs(codes - float(value))))]
    if abs(nearest - float(value)) > 1e-6:   # not a clean code -> leave as-is
        return value
    return inv[nearest]


def _decode_threshold(model, col_name, lo, hi):
    """
    Decode a threshold bracket from encoded to original space.

    The bracket sits BETWEEN two codes, so it has no code of its own: decode both
    bounds and place the threshold between them (codes 1|2 for values 0.0|1.0 give
    'col <= 0.5', not the encoded 'col <= 1.5').

    Returns (threshold, lo_orig, hi_orig, ordered). ordered=False means the decoded
    bounds do not ascend -- either ce numbered this column in reverse (the caller
    flips the operator) or the categories are not numeric at all (the caller falls
    back to set membership).
    """
    inv = _ordinal_inverse_maps(model).get(col_name)
    if not inv:
        return _format_threshold(lo, hi), lo, hi, True

    # An infinite bound has no code. Decoding the finite one is not enough: ce
    # codes need not be value-ordered, so for a reversed column the decoded bound
    # lands on the wrong side. Anchor on the decoded EXTREME instead, which is
    # order-correct by construction.
    if np.isinf(lo) or np.isinf(hi):
        try:
            decoded = [float(v) for v in inv.values()]
        except (TypeError, ValueError):
            return None, None, None, False
        if not decoded:
            return None, None, None, False
        lo_d, hi_d = ((max(decoded), np.inf) if np.isinf(hi)
                      else (-np.inf, min(decoded)))
        return _format_threshold(lo_d, hi_d), lo_d, hi_d, True

    lo_o = _decode_value(model, col_name, lo)
    hi_o = _decode_value(model, col_name, hi)
    try:
        lo_f, hi_f = float(lo_o), float(hi_o)
    except (TypeError, ValueError):
        return None, lo_o, hi_o, False       # non-numeric categories

    if not lo_f < hi_f:
        return None, lo_o, hi_o, False       # reversed codes
    return _format_threshold(lo_f, hi_f), lo_o, hi_o, True


def _reversed_threshold(lo_o, hi_o, op):
    """
    Threshold for a column whose ce codes run opposite to its raw values.

    The encoded test `x_enc <= tau` selects code lo (raw lo_o) and rejects code hi
    (raw hi_o), but hi_o < lo_o. That same partition is still a plain inequality in
    raw space -- it just points the other way:

        encoded:  x_enc <= tau    selects raw {lo_o}, rejects raw {hi_o}
        raw:      x_raw >  midpoint(hi_o, lo_o)

    Returns (threshold, flipped_op), or (None, None) if no numeric ordering exists.
    """
    try:
        lo_f, hi_f = float(lo_o), float(hi_o)
    except (TypeError, ValueError):
        return None, None
    if not (np.isfinite(lo_f) and np.isfinite(hi_f)) or lo_f == hi_f:
        return None, None
    thr = _format_threshold(min(lo_f, hi_f), max(lo_f, hi_f))
    return thr, {"<=": ">", ">": "<="}[op]


# --------------------------------------------------------------------------- #
# 4. per-node condition
# --------------------------------------------------------------------------- #
def _build_condition(model, name, b, op, go_left):
    """
    Turn one node's boundary into a raw-space condition.

    Returns (condition_text, threshold, lo_orig, hi_orig, stated_op, flag) where
    flag is None for an ordinary split, or a status string to record in
    degenerate_nodes. stated_op is the operator actually printed -- it differs from
    `op` for reversed columns, and verify checks against it.
    """
    if b["lo"] is None or b["hi"] is None:
        # column has no support at all: nothing to anchor a threshold to
        always = b["status"] == "always_true"
        text = f"{name}: TRIVIAL ({'always' if always else 'never'} takes left branch)"
        return text, None, None, None, op, b["status"]

    tau, lo_o, hi_o, ordered = _decode_threshold(model, name, b["lo"], b["hi"])
    # trivial splits still produce a real threshold (from their open bracket);
    # they are flagged, but read exactly like any other condition
    flag = None if b["status"] == "ok" else b["status"]

    if ordered:
        return f"{name} {op} {tau:g}", tau, lo_o, hi_o, op, flag

    tau, flip_op = _reversed_threshold(lo_o, hi_o, op)
    if tau is not None:
        return f"{name} {flip_op} {tau:g}", tau, lo_o, hi_o, flip_op, flag

    # genuinely non-numeric categories: no ordering exists
    keep = lo_o if go_left else hi_o
    return f"{name} == {keep!r}", None, lo_o, hi_o, op, "unordered_categories"


# --------------------------------------------------------------------------- #
# 5. main entry point
# --------------------------------------------------------------------------- #
@torch.no_grad()
def explain_gradtree_path(
    model,
    x,
    feature_names=None,
    X_train_raw=None,
    binary_feature_columns=None,
    return_dataframe=False,
    verify=True,
):
    """
    Extract the decision path a single record follows through a GradTree.

    model : fitted GRANDE wrapper with n_estimators == 1
    x     : one raw record (single-row DataFrame, Series, or 1-D array)
    X_train_raw : raw training frame. Optional if fit_explainer_support() was
        already called; passing it here rebuilds the support on every call.
    binary_feature_columns : your 0/1 one-hot columns, if they decode wrongly.
        See resolve_binary_decoding.
    verify : re-check each emitted condition against the model's actual decision
        and warn on disagreement. Keep this on.

    Returns dict:
      rule             -- conditions joined by AND (the headline output)
      path             -- one dict per node on the root->leaf path, with:
                          feature, condition, operator, threshold_raw, value_raw,
                          value_source ('input' | 'reconstructed'), decision,
                          status, boundary_lo/hi, and the encoded/normalized
                          counterparts for debugging
      leaf_index       -- leaf the record reached
      leaf_value       -- leaf logit (binary/regression) or vector
      leaf_weight      -- pre-softmax instance-wise weight (paper section 3.3)
      degenerate_nodes -- splits that are constant over the data, or categorical
                          without an ordering. Filter these out for a rule that
                          explains THIS record:
                              [p for p in res["path"] if p["status"] == "ok"]
      dataframe        -- path as a DataFrame, if return_dataframe=True
    """
    module = model.model
    if module.n_estimators != 1:
        raise ValueError(
            f"explain_gradtree_path supports n_estimators=1 only, got "
            f"{module.n_estimators}."
        )

    if X_train_raw is not None:
        fit_explainer_support(model, X_train_raw)
    if binary_feature_columns is not None:
        # quiet by default: this runs once per record, so the mapping printout
        # would repeat on every call
        resolve_binary_decoding(
            model, binary_feature_columns, X_train_raw=X_train_raw,
            verbose=getattr(model, "_explainer_verbose", False),
        )

    # ---- normalize the record exactly as predict() does ----------------------
    if isinstance(x, pd.Series):
        x_df = x.to_frame().T
    elif isinstance(x, pd.DataFrame):
        x_df = x
    else:
        arr = np.asarray(x)
        x_df = pd.DataFrame(arr.reshape(1, -1) if arr.ndim == 1 else arr)
    if len(x_df) != 1:
        raise ValueError("x must contain exactly one record.")

    x_norm = np.asarray(model.preprocess(x_df.copy()), dtype=np.float32).reshape(1, -1)
    n_cols = x_norm.shape[1]

    normalizer = getattr(model, "normalizer", None)
    x_enc = (normalizer.inverse_transform(x_norm)[0] if normalizer is not None
             else x_norm[0].astype(np.float64))

    # True raw values, straight from the input. The x_enc reconstruction above is
    # only a fallback for columns preprocessing created -- see design note 3.
    try:
        raw_lookup = {c: x_df.iloc[0][c] for c in x_df.columns}
    except Exception:
        raw_lookup = {}

    if feature_names is None:
        feature_names = list(
            getattr(model, "column_names_dataframe", [f"f{j}" for j in range(n_cols)])
        )

    # ---- effective feature + threshold per internal node ---------------------
    e = 0
    local_feat = torch.argmax(module.split_index_array[e], dim=-1)
    thresholds_norm = module.split_values[e].gather(1, local_feat.unsqueeze(1)).squeeze(1)
    global_feat = module.features_by_estimator[e][local_feat]

    xt = torch.as_tensor(x_norm, dtype=torch.float32, device=module.split_values.device)

    # ---- walk root -> leaf ---------------------------------------------------
    path, degenerate = [], []
    node, leaf_index = 0, 0

    for d in range(1, module.depth + 1):
        col = int(global_feat[node].item())
        name = feature_names[col]
        tau_norm = float(thresholds_norm[node].item())
        x_norm_val = float(xt[0, col].item())

        node_result = round(
            float(((F.softsign(torch.tensor(tau_norm - x_norm_val)) + 1) / 2).item())
        )
        go_left = bool(node_result == 1)     # x <= tau
        op = "<=" if go_left else ">"

        # the boundary must separate THIS record, so its value joins the support
        b = _raw_boundary(model, col, tau_norm, x_value=float(x_enc[col]))

        if name in raw_lookup:
            value_orig, value_source = raw_lookup[name], "input"
        else:
            value_orig = _decode_value(model, name, float(x_enc[col]))
            value_source = "reconstructed"

        condition, tau_raw, lo_o, hi_o, stated_op, flag = _build_condition(
            model, name, b, op, go_left
        )
        if flag is not None:
            degenerate.append({"node": node, "feature": name, "status": flag})

        path.append({
            "depth": d,
            "node": node,
            "feature_index": col,
            "feature": name,
            "status": b["status"],
            "condition": condition,
            "operator": stated_op,
            "threshold_raw": tau_raw,
            "value_raw": value_orig,
            "value_source": value_source,
            "decision": "left" if go_left else "right",
            "boundary_lo": lo_o,
            "boundary_hi": hi_o,
            "boundary_lo_encoded": b["lo"],
            "boundary_hi_encoded": b["hi"],
            "threshold_normalized": tau_norm,
            "value_encoded": float(x_enc[col]),
            "value_normalized": x_norm_val,
        })

        bit = 0 if go_left else 1
        leaf_index = (leaf_index << 1) | bit
        node = 2 * node + 1 + bit

    # ---- check the emitted conditions against the model's own decisions ------
    if verify:
        for p in path:
            if p["threshold_raw"] is None:
                continue
            try:
                v = float(p["value_raw"])
            except (TypeError, ValueError):
                continue     # set-membership condition: nothing numeric to compare
            holds = (v <= p["threshold_raw"] if p["operator"] == "<="
                     else v > p["threshold_raw"])
            if not holds:
                warnings.warn(
                    f"Raw condition '{p['condition']}' does not reproduce the "
                    f"model's decision at node {p['node']} "
                    f"(value_raw={p['value_raw']!r}). The threshold for this "
                    f"column should not be trusted."
                )

    leaf_value = module.leaf_classes_array[e][leaf_index].detach().cpu().numpy()
    result = {
        "rule": " AND ".join(p["condition"] for p in path
                             if p["threshold_raw"] is not None),
        "path": path,
        "leaf_index": int(leaf_index),
        "leaf_value": leaf_value if leaf_value.ndim else float(leaf_value),
        "leaf_weight": float(module.estimator_weights[e][leaf_index].item()),
        "degenerate_nodes": degenerate,
    }
    if return_dataframe:
        result["dataframe"] = pd.DataFrame(path)
    return result



def decode_parallel_rule_complete(x_input, w_latent, expl_dict, dt_dict, check_consistency=True):

    from itertools import groupby

    weight_names = np.array(dt_dict['weight_names'])
    original_feature_names = np.array(dt_dict['original_feature_names'])
    
    rules_xz_all = []
    for k,v in expl_dict.items():
        
        k_dict = {}
        row = int(k[0][1:])
        
        col = np.where(w_latent[row]!=0.)[0]
        expr = ''
        for w, x in zip(weight_names[row][col], original_feature_names[col]):
            expr += w + '*' + x + '+'
        
        k_dict['expr'] = expr[:-1]
        k_dict['idx'] = col
        k_dict['w'] = w_latent[row][col].astype(float)
        k_dict['x'] = x_input[col].astype(float)
    
        k_dict['op'] = k[1]
        k_dict['val'] = v
        rules_xz_all.append(k_dict)

    rules_x_all = []
    for k in rules_xz_all:

        w = k['w']
        x = k['x']
        c = k['val']
        
        if c in [np.inf, -np.inf]:
            for enum_idx, feat_idx in enumerate(k['idx']):
                if w[enum_idx]<0:
                    op_new = '>' if k['op']=='<=' else '<='
                    val_new = np.inf if c==-np.inf else -np.inf
                else:
                    op_new = k['op']
                    val_new = c
                rules_x_all.append((feat_idx, 'x'+str(feat_idx), op_new, val_new))            
        else:
            for enum_idx, feat_idx in enumerate(k['idx']):
                val_new = c - (np.sum(w*x) - w[enum_idx]*x[enum_idx])
                val_new /= w[enum_idx]
    
                if w[enum_idx]<0:
                    op_new = '>' if k['op']=='<=' else '<='
                else:
                    op_new = k['op']
    
                rules_x_all.append((feat_idx, 'x'+str(feat_idx), op_new, val_new))

    rules_x_all = list(set(rules_x_all))

    # if check_consistency:
    #     rules_x_df = pd.DataFrame(rules_x_all, columns=['i', 'x', 'op', 'val'])
    #     assert(np.all(rules_x_df.groupby(['i', 'x']).apply(lambda r: r[r.op=='<='].val.min() >= r[r.op=='>'].val.max()).values))

    if check_consistency:
        for feature_idx in range(len(original_feature_names)):
            upper = min(
                (v for i, _, op, v in rules_x_all
                if i == feature_idx and op == "<="),
                default=np.inf,
            )
            lower = max(
                (v for i, _, op, v in rules_x_all
                if i == feature_idx and op == ">"),
                default=-np.inf,
            )
            assert lower < upper, (
                f"Contradictory conditions for x{feature_idx}: "
                f"x > {lower} and x <= {upper}"
            )

    rules_x_all = sorted(rules_x_all, key=lambda row: (row[0], row[2]))
    rules_x_all = [(*g_key, min([v[3] for v in g])) if g_key[2]=='<=' else (*g_key, max([v[3] for v in g]))  
       for g_key, g in groupby(rules_x_all, key= lambda row: (row[0], row[1], row[2]))]

    rules_x_df_dict = { (row[1], row[2]): row[3] for row in rules_x_all}

    expl_dict_new = {}
    for x in original_feature_names:
        for op in ['<=', '>']:
            if (x, op) not in rules_x_df_dict:
                expl_dict_new[(x, op)] = np.inf if op=='<=' else -np.inf
            else:
                expl_dict_new[(x, op)] = rules_x_df_dict[(x, op)]
           
    return expl_dict_new