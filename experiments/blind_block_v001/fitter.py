"""Observation-only student fitting and frozen coefficient-library transfer.

Permitted inputs are observation arrays, an independently generated fitting
seed, a frozen development library, and the restricted fitting configuration.
No teacher module, teacher specification, source label, or result file is read.
"""
from __future__ import annotations

import hashlib
import json
import time

import numpy as np
from scipy.optimize import least_squares

import models


OBSERVATION_KEYS = {"id", "fit_seed", "x", "y", "xv", "yv", "mu", "sd"}
CONFIG_KEYS = {"fitting", "thresholds", "arms", "scramble_seed"}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def _rng(seed, *parts):
    payload = json.dumps([int(seed), *parts], separators=(",", ":")).encode("utf-8")
    number = int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")
    return np.random.default_rng(number)


def _configuration(q):
    if set(q) != CONFIG_KEYS:
        raise ValueError("Fitter requires only fitting, thresholds, arms and scramble_seed")
    f = q["fitting"]
    if tuple(f["activations"]) != models.ACTIVATIONS:
        raise ValueError("Activation order differs from the frozen candidate bank")
    if q["arms"] != ["warm", "cold", "scrambled"]:
        raise ValueError("The three initialization arms must preserve frozen order")
    if f["bank_size"] != 32 or f["development_starts"] != 3 or f["online_starts"] != 2:
        raise ValueError("This experiment fixes bank/development/online counts at 32/3/2")
    return f


def _observations(obs):
    if set(obs) != OBSERVATION_KEYS:
        raise ValueError("Unexpected observation fields; teacher metadata is not permitted")
    data = dict(id=str(obs["id"]), fit_seed=int(obs["fit_seed"]),
                mu=float(obs["mu"]), sd=float(obs["sd"]))
    for key in ("x", "y", "xv", "yv"):
        data[key] = np.asarray(obs[key], dtype=np.float64)
        if data[key].ndim != 1 or not len(data[key]) or not np.isfinite(data[key]).all():
            raise ValueError("Observations must be finite nonempty sample vectors")
    if data["x"].shape != data["y"].shape or data["xv"].shape != data["yv"].shape:
        raise ValueError("Input/output observation shapes disagree")
    if not np.isfinite(data["mu"]) or not np.isfinite(data["sd"]) or data["sd"] <= 0:
        raise ValueError("Invalid normalization")
    return data


def _errors(predicted, observed):
    delta = np.asarray(predicted) - np.asarray(observed)
    mse = float(np.mean(delta * delta))
    result = [float(np.sqrt(mse)), float(np.max(np.abs(delta)))]
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite student error")
    return result, mse


def _risk(errors, q):
    return max(float(errors[0]) / q["thresholds"]["rmse"],
               float(errors[1]) / q["thresholds"]["max_abs"])


def _new_cost():
    return dict(ls_calls=0, bank_candidates=0, nonlinear_fits=0, affine_fits=0,
                nfev=0, njev=0, residual_calls=0, jacobian_calls=0,
                bank_cpu_seconds=0., bank_wall_seconds=0.,
                nonlinear_cpu_seconds=0., nonlinear_wall_seconds=0.,
                affine_cpu_seconds=0., affine_wall_seconds=0.,
                selection_cpu_seconds=0., selection_wall_seconds=0.,
                cpu_seconds=0., wall_seconds=0., status_counts={})


def _account_record(cost, record, affine=False):
    key = "affine" if affine else "nonlinear"
    cost[key + "_fits"] += 1
    cost[key + "_cpu_seconds"] += record["cpu_seconds"]
    cost[key + "_wall_seconds"] += record["wall_seconds"]
    for field in ("nfev", "njev", "residual_calls", "jacobian_calls"):
        cost[field] += record[field]
    status = str(record["status"])
    cost["status_counts"][status] = cost["status_counts"].get(status, 0) + 1


def _record_metadata(arm, model, start, donor_id, bank_index):
    return dict(arm=arm, graph_id=int(model["id"]), start=int(start),
                donor_id=donor_id, bank_index=int(bank_index), slots=int(model["slots"]))


def _optimize(p0, model, obs, q, arm, start, donor_id, bank_index, max_nfev):
    begin_cpu, begin_wall = time.process_time(), time.perf_counter()
    p0 = np.asarray(p0, dtype=np.float64).copy()
    settings = q["fitting"]
    initial_train, _ = _errors(models.predict(p0, model, obs["x"]), obs["y"])
    initial_val, _ = _errors(models.predict(p0, model, obs["xv"]), obs["yv"])
    calls = dict(residual=0, jacobian=0)

    def residual(p):
        calls["residual"] += 1
        return models.predict(p, model, obs["x"]) - obs["y"]

    def jacobian(p):
        calls["jacobian"] += 1
        return models.predict(p, model, obs["x"], jac=True)[1]

    answer = least_squares(residual, p0, jac=jacobian,
                           bounds=(-settings["bound"], settings["bound"]), method="trf",
                           max_nfev=max_nfev, ftol=settings["ftol"],
                           xtol=settings["xtol"], gtol=settings["gtol"])
    train, _ = _errors(models.predict(answer.x, model, obs["x"]), obs["y"])
    val, _ = _errors(models.predict(answer.x, model, obs["xv"]), obs["yv"])
    if not np.isfinite(answer.x).all() or np.max(np.abs(answer.x)) > settings["bound"] + 1e-10:
        raise FloatingPointError("Invalid optimized coefficients")
    if calls["residual"] != answer.nfev or calls["jacobian"] != answer.njev:
        raise AssertionError("Measured optimizer calls disagree with SciPy counters")
    return dict(**_record_metadata(arm, model, start, donor_id, bank_index),
                p0=p0.tolist(), p=answer.x.tolist(), initial_train=initial_train,
                initial_val=initial_val, train=train, val=val,
                nfev=int(answer.nfev), njev=int(answer.njev), status=int(answer.status),
                residual_calls=calls["residual"], jacobian_calls=calls["jacobian"],
                optimality=float(answer.optimality),
                cpu_seconds=time.process_time() - begin_cpu,
                wall_seconds=time.perf_counter() - begin_wall)


def _affine(model, obs, q, arm):
    begin_cpu, begin_wall = time.process_time(), time.perf_counter()
    p = models.calibrate(np.zeros(2), model, obs["x"], obs["y"], q)
    train, mse = _errors(models.predict(p, model, obs["x"]), obs["y"])
    val, _ = _errors(models.predict(p, model, obs["xv"]), obs["yv"])
    record = dict(**_record_metadata(arm, model, 0, None, 0),
                  p0=p.tolist(), p=p.tolist(), initial_train=train, initial_val=val,
                  train=list(train), val=list(val), nfev=0, njev=0, status=100,
                  residual_calls=0, jacobian_calls=0,
                  cpu_seconds=time.process_time() - begin_cpu,
                  wall_seconds=time.perf_counter() - begin_wall)
    bank = dict(arm=arm, graph_id=int(model["id"]),
                candidates=[dict(bank_index=0, donor_id=None, p0=p.tolist(),
                                 initial_train=list(train), train_mse=mse)],
                ranking=[0], selected_bank_indices=[0], ls_calls=1,
                cost_category="affine", cpu_seconds=record["cpu_seconds"],
                wall_seconds=record["wall_seconds"])
    return record, bank


def fit_development(obs, q):
    begin_cpu, begin_wall = time.process_time(), time.perf_counter()
    settings, data = _configuration(q), _observations(obs)
    records, by_graph, cost = [], {}, _new_cost()
    for model in models.candidate_bank():
        first = len(records)
        if model["top"] == "affine":
            record, _ = _affine(model, data, q, "dev")
            records.append(record)
            cost["ls_calls"] += 1
            cost["bank_candidates"] += 1
            _account_record(cost, record, affine=True)
        else:
            for start in range(settings["development_starts"]):
                bc, bw = time.process_time(), time.perf_counter()
                p = models.random_parameters(model, _rng(data["fit_seed"], "development", model["id"], start), settings["bound"])
                p0 = models.calibrate(p, model, data["x"], data["y"], q)
                cost["bank_cpu_seconds"] += time.process_time() - bc
                cost["bank_wall_seconds"] += time.perf_counter() - bw
                cost["ls_calls"] += 1
                cost["bank_candidates"] += 1
                record = _optimize(p0, model, data, q, "dev", start, None, start,
                                   settings["development_max_nfev"])
                records.append(record)
                _account_record(cost, record)
        sc, sw = time.process_time(), time.perf_counter()
        by_graph[str(model["id"])] = min(range(first, len(records)),
                                         key=lambda i: (_risk(records[i]["val"], q), i))
        cost["selection_cpu_seconds"] += time.process_time() - sc
        cost["selection_wall_seconds"] += time.perf_counter() - sw
    cost["cpu_seconds"] = time.process_time() - begin_cpu
    cost["wall_seconds"] = time.perf_counter() - begin_wall
    return dict(id=data["id"], fit_seed=data["fit_seed"], mu=data["mu"], sd=data["sd"],
                records=records, by_graph=by_graph, cost=cost)


def build_library(development_records, q):
    settings = _configuration(q)
    count = settings["bank_size"]
    if len(development_records) != count:
        raise ValueError("Every one of the 32 development teachers must supply a donor")
    donors = [str(r["id"]) for r in development_records]
    if len(set(donors)) != count:
        raise ValueError("Development donor IDs must be unique")
    bank = models.candidate_bank()
    expected = 1 + 38 * settings["development_starts"]
    for record in development_records:
        if len(record["records"]) != expected or set(record["by_graph"]) != {str(m["id"]) for m in bank}:
            raise ValueError("Incomplete development candidate records")
    entries = []
    for model in bank:
        gid = model["id"]
        out = models.output_indices(model)
        internal = [j for j in range(model["slots"]) if j not in out]
        warm = []
        for source in development_records:
            candidates = [i for i, r in enumerate(source["records"]) if r["graph_id"] == gid]
            required = 1 if model["top"] == "affine" else settings["development_starts"]
            if len(candidates) != required:
                raise ValueError("Development graph has the wrong start count")
            selected = min(candidates, key=lambda i: (_risk(source["records"][i]["val"], q), i))
            if source["by_graph"][str(gid)] != selected:
                raise ValueError("Development donor was not selected by validation risk")
            p = np.asarray(source["records"][selected]["p"], dtype=np.float64)
            if p.shape != (model["slots"],) or not np.isfinite(p).all() or np.max(np.abs(p)) > settings["bound"] + 1e-10:
                raise ValueError("Invalid development coefficients")
            warm.append(dict(donor_id=str(source["id"]), source_record_index=selected,
                             p=p.tolist(), p_raw=models.denormalize(p, model, source["mu"], source["sd"]).tolist()))
        matrix = np.asarray([d["p"] for d in warm], dtype=np.float64)
        scrambled = np.zeros_like(matrix)
        permutations = {}
        for column in internal:
            order = _rng(q["scramble_seed"], "scramble", gid, column).permutation(count)
            permutations[str(column)] = order.tolist()
            scrambled[:, column] = matrix[order, column]
        entries.append(dict(graph_id=gid, model=model, internal_indices=internal,
                            output_indices=out, warm=warm,
                            scrambled=[dict(donor_id=None, p=p.tolist()) for p in scrambled],
                            column_permutations=permutations))
    library = dict(schema=1, bank_size=count, donor_ids=donors, graphs=entries,
                   development_digests=[dict(donor_id=str(r["id"]), sha256=_digest(r)) for r in development_records])
    library["sha256"] = _digest(library)
    return library


def _library_entries(library, q):
    settings = q["fitting"]
    if library["schema"] != 1 or library["bank_size"] != settings["bank_size"]:
        raise ValueError("Unsupported frozen library")
    if len(library["donor_ids"]) != settings["bank_size"] or len(set(library["donor_ids"])) != settings["bank_size"]:
        raise ValueError("Incomplete or repeated donors")
    if library["sha256"] != _digest({k: v for k, v in library.items() if k != "sha256"}):
        raise ValueError("Library digest mismatch")
    if len(library["graphs"]) != 39:
        raise ValueError("Incomplete graph library")
    entries = {}
    for expected, entry in zip(models.candidate_bank(), library["graphs"]):
        if entry["graph_id"] != expected["id"] or entry["model"] != expected:
            raise ValueError("Library graph order differs from the frozen bank")
        for name in ("warm", "scrambled"):
            if len(entry[name]) != settings["bank_size"]:
                raise ValueError("Library candidate count mismatch")
        if [d["donor_id"] for d in entry["warm"]] != library["donor_ids"]:
            raise ValueError("Warm donor order mismatch")
        entries[expected["id"]] = entry
    return entries


def _initialization_bank(model, obs, entry, arm, q):
    begin_cpu, begin_wall = time.process_time(), time.perf_counter()
    settings = q["fitting"]
    generator = _rng(obs["fit_seed"], "confirmation", "cold", model["id"]) if arm == "cold" else None
    candidates = []
    for index in range(settings["bank_size"]):
        if arm == "cold":
            p = models.random_parameters(model, generator, settings["bound"])
            donor = None
        else:
            source = entry[arm][index]
            p = np.asarray(source["p"], dtype=np.float64)
            donor = source["donor_id"]
        p0 = models.calibrate(p, model, obs["x"], obs["y"], q)
        errors, mse = _errors(models.predict(p0, model, obs["x"]), obs["y"])
        candidates.append(dict(bank_index=index, donor_id=donor, p0=p0.tolist(),
                               initial_train=errors, train_mse=mse))
    ranking = sorted(range(len(candidates)), key=lambda j: (candidates[j]["train_mse"], j))
    return dict(arm=arm, graph_id=model["id"], candidates=candidates, ranking=ranking,
                selected_bank_indices=ranking[:settings["online_starts"]],
                ls_calls=len(candidates), cost_category="bank_search",
                cpu_seconds=time.process_time() - begin_cpu,
                wall_seconds=time.perf_counter() - begin_wall)


def fit_confirmation(obs, library, q):
    begin_cpu, begin_wall = time.process_time(), time.perf_counter()
    settings, data = _configuration(q), _observations(obs)
    entries = _library_entries(library, q)
    if data["id"] in library["donor_ids"]:
        raise ValueError("A development donor cannot be a confirmation target")
    records, selections, banks, costs = [], {}, [], {}
    for arm in q["arms"]:
        ac, aw = time.process_time(), time.perf_counter()
        cost = _new_cost()
        first = len(records)
        for model in models.candidate_bank():
            if model["top"] == "affine":
                record, bank = _affine(model, data, q, arm)
                records.append(record)
                banks.append(bank)
                cost["ls_calls"] += 1
                cost["bank_candidates"] += 1
                _account_record(cost, record, affine=True)
                continue
            bank = _initialization_bank(model, data, entries[model["id"]], arm, q)
            banks.append(bank)
            cost["ls_calls"] += bank["ls_calls"]
            cost["bank_candidates"] += len(bank["candidates"])
            cost["bank_cpu_seconds"] += bank["cpu_seconds"]
            cost["bank_wall_seconds"] += bank["wall_seconds"]
            for start, index in enumerate(bank["selected_bank_indices"]):
                candidate = bank["candidates"][index]
                record = _optimize(candidate["p0"], model, data, q, arm, start,
                                   candidate["donor_id"], index, settings["max_nfev"])
                records.append(record)
                _account_record(cost, record)
        sc, sw = time.process_time(), time.perf_counter()
        local = records[first:]
        for stage in ("fit", "fixed"):
            selections[arm + "_" + stage] = first + models.select(local, q, stage=stage)
        cost["selection_cpu_seconds"] += time.process_time() - sc
        cost["selection_wall_seconds"] += time.perf_counter() - sw
        cost["cpu_seconds"] = time.process_time() - ac
        cost["wall_seconds"] = time.perf_counter() - aw
        costs[arm] = cost
    total_cpu, total_wall = time.process_time() - begin_cpu, time.perf_counter() - begin_wall
    return dict(id=data["id"], fit_seed=data["fit_seed"], mu=data["mu"], sd=data["sd"],
                records=records, selections=selections, initialization_banks=banks, cost=costs,
                library_sha256=library["sha256"], total_cpu_seconds=total_cpu, total_wall_seconds=total_wall,
                shared_validation_cpu_seconds=max(0., total_cpu - sum(c["cpu_seconds"] for c in costs.values())),
                shared_validation_wall_seconds=max(0., total_wall - sum(c["wall_seconds"] for c in costs.values())))
