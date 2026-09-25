"""Stage 0 gates G0.1-G0.5 and the data profile (spec section 7).

Every check runs as SQL in DuckDB over the Parquet cache rather than in Python: the
three source files hold 12.5M rows per split, and materialising those ID columns as
Python strings would blow the memory budget on this machine. The unit tests call the
same functions against small registered frames, so each rule has one implementation.
"""
from __future__ import annotations

from pathlib import Path

import duckdb

from src.io_utils import read_json, write_gates

MEMORY_LIMIT = "2GB"
TEMP_DIR = "artifacts/duckdb_tmp"


def connect(threads: int = 4, memory_limit: str = MEMORY_LIMIT) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(f"SET threads={threads}")
    con.execute("SET preserve_insertion_order=false")
    Path(TEMP_DIR).mkdir(parents=True, exist_ok=True)
    con.execute(f"SET temp_directory='{TEMP_DIR}'")
    return con


def check_row_counts(measured: int, expected: int, tolerance: int = 1) -> tuple[bool, int]:
    """G0.1. The spec's published figures count the header line, so data rows run one
    short of them; the gate allows a difference of at most `tolerance`."""
    diff = measured - expected
    return abs(diff) <= tolerance, diff


def check_id_integrity(con, sources: dict[int, str]) -> dict:
    """G0.3: entity_id unique inside each file, prefix matching the file it came from,
    and no ID appearing in two files. `sources` maps source number -> table name."""
    duplicate_ids = wrong_prefix = 0
    for source, table in sources.items():
        duplicate_ids += con.execute(
            f"SELECT count(*) FROM (SELECT entity_id FROM {table} "
            "GROUP BY entity_id HAVING count(*) > 1)"
        ).fetchone()[0]
        wrong_prefix += con.execute(
            f"SELECT count(*) FROM {table} WHERE entity_id NOT LIKE 'S{source}-%'"
        ).fetchone()[0]

    union = " UNION ALL ".join(
        f"SELECT DISTINCT entity_id, {s} AS src FROM {t}" for s, t in sources.items()
    )
    cross_file_ids = con.execute(
        f"SELECT count(*) FROM (SELECT entity_id FROM ({union}) "
        "GROUP BY entity_id HAVING count(DISTINCT src) > 1)"
    ).fetchone()[0]

    out = {
        "duplicate_ids": int(duplicate_ids),
        "wrong_prefix": int(wrong_prefix),
        "cross_file_ids": int(cross_file_ids),
    }
    out["total_violations"] = sum(out.values())
    return out


def check_gt_coverage(con, s1_table: str, gt_entities_table: str) -> dict:
    """G0.4: every train S1 record appears exactly once in the ground truth."""
    missing = con.execute(
        f"SELECT count(*) FROM {s1_table} s WHERE NOT EXISTS "
        f"(SELECT 1 FROM {gt_entities_table} g WHERE g.s1_id = s.entity_id)"
    ).fetchone()[0]
    duplicated = con.execute(
        f"SELECT coalesce(sum(n - 1), 0) FROM (SELECT count(*) AS n FROM {gt_entities_table} "
        "GROUP BY s1_id HAVING count(*) > 1)"
    ).fetchone()[0]
    extra = con.execute(
        f"SELECT count(*) FROM {gt_entities_table} g WHERE NOT EXISTS "
        f"(SELECT 1 FROM {s1_table} s WHERE s.entity_id = g.s1_id)"
    ).fetchone()[0]
    out = {
        "missing_from_gt": int(missing),
        "duplicated_in_gt": int(duplicated),
        "extra_in_gt": int(extra),
    }
    out["total_violations"] = sum(out.values())
    return out


def check_gt_targets(con, links_table: str, pool_table: str, reported_duplicates: int = 0) -> dict:
    """G0.5: every matched ID exists in the S2/S3 pool, no S1- ID is a match target, and
    no ID repeats inside one entity's list.

    The duplicate count comes from two places because neither sees it alone:
    gt_links.parquet is stored de-duplicated, so SQL over it reports 0, while the ingest
    pass counts what it collapsed. The larger of the two is the honest figure.
    """
    s1_targets = con.execute(
        f"SELECT count(*) FROM {links_table} WHERE match_id LIKE 'S1-%'"
    ).fetchone()[0]
    unknown = con.execute(
        f"SELECT count(*) FROM {links_table} l WHERE NOT EXISTS "
        f"(SELECT 1 FROM {pool_table} p WHERE p.entity_id = l.match_id)"
    ).fetchone()[0]
    stored_duplicates = con.execute(
        f"SELECT coalesce(sum(n - 1), 0) FROM (SELECT count(*) AS n FROM {links_table} "
        "GROUP BY s1_id, match_id HAVING count(*) > 1)"
    ).fetchone()[0]
    out = {
        "s1_targets": int(s1_targets),
        "unknown_targets": int(unknown),
        "duplicate_in_list": max(int(stored_duplicates), int(reported_duplicates)),
        "duplicate_in_list_stored": int(stored_duplicates),
        "duplicate_in_list_reported": int(reported_duplicates),
    }
    out["total_violations"] = (
        out["s1_targets"] + out["unknown_targets"] + out["duplicate_in_list"]
    )
    return out


def _profile_sources(con, metrics: dict) -> None:
    """Country values and per-country field quality. Country is read as an open set:
    values are counted as they appear, never mapped to a fixed list (H9)."""
    country: dict = {}
    for s in (1, 2, 3):
        rows = con.execute(
            f"SELECT country_raw, count(*) AS n FROM s{s} GROUP BY 1 ORDER BY n DESC, 1"
        ).fetchall()
        country[f"source{s}"] = {(v if v is not None else "<null>"): int(n) for v, n in rows}
        country[f"source{s}_distinct"] = len(rows)
        country[f"source{s}_empty"] = int(con.execute(
            f"SELECT count(*) FROM s{s} WHERE country_raw IS NULL OR trim(country_raw) = ''"
        ).fetchone()[0])
    metrics["country.values"] = country

    fields: dict = {}
    for s in (1, 2, 3):
        fields[f"source{s}"] = [
            {
                "country": r[0], "n": int(r[1]),
                "name_empty_rate": r[2], "addr_empty_rate": r[3],
                "name_chars_p50": r[4], "addr_chars_p50": r[5],
                "addr_has_digit": r[6], "addr_has_5_6_digit_group": r[7],
                "non_ascii_share": r[8],
            }
            for r in con.execute(f"""
                SELECT country_raw, count(*),
                  round(avg(CASE WHEN name_raw IS NULL OR name_raw = '' THEN 1 ELSE 0 END), 6),
                  round(avg(CASE WHEN address_raw IS NULL OR address_raw = '' THEN 1 ELSE 0 END), 6),
                  round(median(length(name_raw)), 1),
                  round(median(length(address_raw)), 1),
                  round(avg(CASE WHEN regexp_matches(coalesce(address_raw, ''), '[0-9]')
                                 THEN 1 ELSE 0 END), 6),
                  round(avg(CASE WHEN regexp_matches(coalesce(address_raw, ''), '[0-9]{{5,6}}')
                                 THEN 1 ELSE 0 END), 6),
                  round(avg(CASE WHEN regexp_matches(
                                   coalesce(name_raw, '') || coalesce(address_raw, ''),
                                   '^[[:ascii:]]*$') THEN 0 ELSE 1 END), 6)
                FROM s{s} GROUP BY 1 ORDER BY 2 DESC, 1
            """).fetchall()
        ]
    metrics["fields"] = fields

    dups: dict = {}
    for s in (2, 3):
        row = con.execute(f"""
            SELECT count(*), coalesce(sum(n), 0), coalesce(max(n), 0) FROM (
              SELECT count(*) AS n FROM s{s}
              GROUP BY name_raw, address_raw, country_raw HAVING count(*) > 1)
        """).fetchone()
        dups[f"source{s}"] = {
            "duplicate_groups": int(row[0]),
            "records_in_duplicate_groups": int(row[1]),
            "largest_group": int(row[2]),
        }
    metrics["dups"] = dups


def _profile_labels(con, metrics: dict, sdir: Path) -> None:
    """Label-side profile: only the train split has labels. Nothing here infers a label."""
    metrics["gt.links"] = int(con.execute("SELECT count(*) FROM links").fetchone()[0])
    n_ent = int(con.execute("SELECT count(*) FROM ents").fetchone()[0])
    n_sing = int(con.execute("SELECT count(*) FROM ents WHERE is_singleton").fetchone()[0])
    metrics["gt.singletons"] = {
        "count": n_sing, "n_entities": n_ent,
        "share": round(n_sing / n_ent, 6) if n_ent else 0.0,
    }
    metrics["gt.match_hist"] = {
        str(k): int(v) for k, v in con.execute("""
            SELECT CASE WHEN n_matches >= 20 THEN 'e_20+'
                        WHEN n_matches >= 10 THEN 'd_10-19'
                        WHEN n_matches >= 5 THEN 'c_5-9'
                        ELSE 'a_' || cast(n_matches AS VARCHAR) END AS bucket, count(*)
            FROM ents GROUP BY 1 ORDER BY 1
        """).fetchall()
    }
    metrics["gt.match_hist"]["max"] = int(
        con.execute("SELECT max(n_matches) FROM ents").fetchone()[0])
    metrics["gt.source_mix"] = {
        k: int(v) for k, v in con.execute("""
            SELECT CASE WHEN n_s2 > 0 AND n_s3 > 0 THEN 'both'
                        WHEN n_s2 > 0 THEN 's2_only'
                        WHEN n_s3 > 0 THEN 's3_only'
                        ELSE 'none' END, count(*)
            FROM ents GROUP BY 1 ORDER BY 1
        """).fetchall()
    }

    # H2: does any pool record belong to more than one S1 entity? If so, the "one owner"
    # assumption behind a winner-take-all decision rule is unsafe and must be flagged.
    multi = int(con.execute(
        "SELECT count(*) FROM (SELECT match_id FROM links "
        "GROUP BY match_id HAVING count(DISTINCT s1_id) > 1)"
    ).fetchone()[0])
    metrics["gt.multi_owner_ids"] = multi
    metrics.setdefault("flags", {})["one_owner_unsafe"] = multi > 0
    if multi:
        con.execute(f"""
            COPY (SELECT match_id, count(DISTINCT s1_id) AS n_owners,
                         string_agg(DISTINCT s1_id, ',') AS owners
                  FROM links GROUP BY match_id HAVING count(DISTINCT s1_id) > 1
                  ORDER BY n_owners DESC, match_id LIMIT 20)
            TO '{sdir / "multi_owner.tsv"}' (FORMAT CSV, DELIMITER E'\\t', HEADER)
        """)

    unowned: dict = {}
    for s in (2, 3):
        row = con.execute(f"""
            SELECT count(*), sum(CASE WHEN l.match_id IS NULL THEN 1 ELSE 0 END)
            FROM s{s} p LEFT JOIN (SELECT DISTINCT match_id FROM links) l
              ON l.match_id = p.entity_id
        """).fetchone()
        unowned[f"source{s}"] = {
            "records": int(row[0]), "unowned": int(row[1]),
            "share": round(row[1] / row[0], 6) if row[0] else 0.0,
        }
    metrics["pool.unowned_share"] = unowned

    # H9 / premise of G1.4: how often do the two sides of a true pair disagree on country?
    # If this is non-trivial, blocking strictly on country loses real matches.
    con.execute("""
        CREATE OR REPLACE VIEW link_country AS
        SELECT l.s1_id, l.match_id, s1.country_raw AS c1, m.country_raw AS cm
        FROM links l
        JOIN s1 ON s1.entity_id = l.s1_id
        JOIN (SELECT entity_id, country_raw FROM s2
              UNION ALL SELECT entity_id, country_raw FROM s3) m
          ON m.entity_id = l.match_id
    """)
    row = con.execute("""
        SELECT count(*),
               sum(CASE WHEN c1 IS NOT DISTINCT FROM cm THEN 0 ELSE 1 END),
               sum(CASE WHEN lower(trim(coalesce(c1, ''))) =
                             lower(trim(coalesce(cm, ''))) THEN 0 ELSE 1 END)
        FROM link_country
    """).fetchone()
    pairs = int(row[0])
    metrics["country.cross_pair_share"] = {
        "pairs": pairs,
        "raw_differs": int(row[1]),
        "raw_differs_share": round(row[1] / pairs, 6) if pairs else 0.0,
        "normalized_differs": int(row[2]),
        "normalized_differs_share": round(row[2] / pairs, 6) if pairs else 0.0,
    }
    metrics["country.cross_pair_examples"] = [
        {"c1": a, "cm": b, "n": int(n)} for a, b, n in con.execute("""
            SELECT coalesce(c1, '<null>'), coalesce(cm, '<null>'), count(*) AS n
            FROM link_country
            WHERE lower(trim(coalesce(c1, ''))) <> lower(trim(coalesce(cm, '')))
            GROUP BY 1, 2 ORDER BY n DESC, 1, 2 LIMIT 20
        """).fetchall()
    ]

    # Samples for eyeballing. Pick the link rows first (three narrow columns), then fetch
    # text for just those few hundred rows, instead of windowing over all 7.6M links.
    con.execute("""
        CREATE OR REPLACE TEMP TABLE sample_links AS
        SELECT s1_id, match_id, country FROM (
          SELECT l.s1_id, l.match_id, s1.country_raw AS country,
                 row_number() OVER (PARTITION BY s1.country_raw ORDER BY l.s1_id, l.match_id) AS rn
          FROM links l JOIN s1 ON s1.entity_id = l.s1_id
        ) WHERE rn <= 100
    """)
    con.execute(f"""
        COPY (
          SELECT k.country, k.s1_id, s1.name_raw AS s1_name, s1.address_raw AS s1_addr,
                 s1.country_raw AS s1_country, k.match_id, m.name_raw AS match_name,
                 m.address_raw AS match_addr, m.country_raw AS match_country
          FROM sample_links k
          JOIN s1 ON s1.entity_id = k.s1_id
          JOIN (SELECT entity_id, name_raw, address_raw, country_raw FROM s2
                UNION ALL SELECT entity_id, name_raw, address_raw, country_raw FROM s3) m
            ON m.entity_id = k.match_id
          ORDER BY k.country, k.s1_id, k.match_id
        ) TO '{sdir / "true_pairs_by_country.tsv"}' (FORMAT CSV, DELIMITER E'\\t', HEADER)
    """)


def verify(cfg, mode: str) -> tuple[dict, bool]:
    con = connect(threads=cfg.stage2.threads)
    sdir = Path(cfg.paths.reports) / "stage0_samples"
    sdir.mkdir(parents=True, exist_ok=True)
    gates: list[dict] = []
    metrics: dict = {"stage": 0, "mode": mode, "config_hash": cfg.hash}

    for split in ("train", "test"):
        adir = Path(cfg.paths.artifacts) / split
        for s in (1, 2, 3):
            con.execute(f"CREATE OR REPLACE VIEW s{s} AS "
                        f"SELECT * FROM read_parquet('{adir / f'raw_s{s}.parquet'}')")
        con.execute("CREATE OR REPLACE VIEW pool AS "
                    "SELECT entity_id FROM s2 UNION ALL SELECT entity_id FROM s3")

        run_metrics = read_json(f"{cfg.paths.reports}/stage0_run_{split}_{mode}.json")
        expected = getattr(cfg.ingest.expected_rows, split)
        sm: dict = {"files": run_metrics["files"]}

        for name, info in sorted(run_metrics["files"].items()):
            exp = getattr(expected, "ground_truth" if name == "ground_truth" else name)
            ok, diff = check_row_counts(info["rows"], exp, tolerance=cfg.gates.g0_1_tolerance)
            gates.append({
                "gate": f"G0.1 {split}/{name}",
                "threshold": f"within {cfg.gates.g0_1_tolerance} of {exp:,}",
                "measured": f"{info['rows']:,} (diff {diff:+d})",
                "status": "PASS" if ok else "FAIL",
            })
            if "malformed_rows" in info:
                clean = info["malformed_rows"] == 0
                gates.append({
                    "gate": f"G0.2 {split}/{name}", "threshold": "0 malformed rows",
                    "measured": f"{info['malformed_rows']} malformed, "
                                f"{info['replaced_chars']} replacement chars",
                    "status": "PASS" if clean else "FAIL",
                })

        ids = check_id_integrity(con, {1: "s1", 2: "s2", 3: "s3"})
        sm["id_integrity"] = ids
        gates.append({
            "gate": f"G0.3 {split}", "threshold": "0 violations",
            "measured": f"duplicate={ids['duplicate_ids']} prefix={ids['wrong_prefix']} "
                        f"cross_file={ids['cross_file_ids']}",
            "status": "PASS" if ids["total_violations"] == 0 else "FAIL",
        })

        if split == "train":
            con.execute("CREATE OR REPLACE VIEW links AS "
                        f"SELECT * FROM read_parquet('{adir / 'gt_links.parquet'}')")
            con.execute("CREATE OR REPLACE VIEW ents AS "
                        f"SELECT * FROM read_parquet('{adir / 'gt_entities.parquet'}')")

            cov = check_gt_coverage(con, "s1", "ents")
            sm["gt_coverage"] = cov
            gates.append({
                "gate": "G0.4", "threshold": "every S1 exactly once",
                "measured": f"missing={cov['missing_from_gt']} "
                            f"duplicated={cov['duplicated_in_gt']} extra={cov['extra_in_gt']}",
                "status": "PASS" if cov["total_violations"] == 0 else "FAIL",
            })

            gt_info = run_metrics["files"]["ground_truth"]
            tgt = check_gt_targets(con, "links", "pool",
                                   reported_duplicates=gt_info.get("duplicate_in_list", 0))
            sm["gt_targets"] = tgt
            gates.append({
                "gate": "G0.5", "threshold": "0 violations",
                "measured": f"s1_targets={tgt['s1_targets']} "
                            f"unknown={tgt['unknown_targets']} "
                            f"duplicate_in_list={tgt['duplicate_in_list']}",
                "status": "PASS" if tgt["total_violations"] == 0 else "FAIL",
            })

        _profile_sources(con, sm)
        if split == "train":
            _profile_labels(con, sm, sdir)
        metrics[split] = sm

    metrics["pool.ratio"] = {
        split: round(
            (metrics[split]["files"]["source2"]["rows"]
             + metrics[split]["files"]["source3"]["rows"])
            / metrics[split]["files"]["source1"]["rows"], 4)
        for split in ("train", "test")
    }

    con.close()
    ok = write_gates(gates, f"{cfg.paths.reports}/stage0_gates_{mode}.md")
    if not ok:
        Path(cfg.paths.reports, "BLOCKERS.md").write_text(
            "# Blockers\n\n## Stage 0\n\nOne or more of gates G0.1-G0.5 failed. See "
            f"`reports/stage0_gates_{mode}.md` for the measured values. Per the spec's "
            "gate discipline, later stages must not run until these are resolved.\n"
        )
    return metrics, ok
