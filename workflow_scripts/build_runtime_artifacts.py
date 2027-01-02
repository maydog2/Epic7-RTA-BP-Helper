"""Refresh match-derived runtime artifacts, reranker stats, and hero appearance from JSONL."""

from __future__ import annotations

import argparse
import pickle
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.first_pick_recommender import FirstPickRecord, load_first_pick_records_from_raw  # noqa: E402
from generate_response_stats import refresh_response_stats  # noqa: E402
from generate_synergy_stats import refresh_synergy_stats  # noqa: E402
from hero_details_io import DEFAULT_HERO_DETAILS_PATH  # noqa: E402
from backend.preban_recommender import load_preban_counts_from_raw  # noqa: E402
from backend.runtime_paths import (  # noqa: E402
    FINAL_BAN_EVALUATION_PATH,
    FINAL_BAN_STATS_PATH,
    FIRST_PICK_RECORDS_PATH,
    PREBAN_STATS_PATH,
    RUNTIME_DATA_DIR,
)
from evaluate_final_ban_hybrid import run_evaluation  # noqa: E402
from generate_final_ban_stats import refresh_final_ban_stats  # noqa: E402
from update_hero_details_appearance_stats import (  # noqa: E402
    DEFAULT_RAW_PATH,
    update_hero_details,
)


def _counter_map(counter: Counter[str]) -> dict[str, int]:
    return dict(counter)


def _serialize_preban_counts(
    by_context: dict[str, dict[str, Counter[str]]],
    combined: dict[str, Counter[str]],
) -> dict[str, object]:
    return {
        "by_context": {
            fps: {side: _counter_map(counter) for side, counter in sides.items()}
            for fps, sides in by_context.items()
        },
        "combined": {side: _counter_map(counter) for side, counter in combined.items()},
    }


def refresh_match_derived_stats(
    *,
    raw_path: Path = DEFAULT_RAW_PATH,
    hero_details_path: Path = DEFAULT_HERO_DETAILS_PATH,
    skip_appearance: bool = False,
    skip_reranker: bool = False,
) -> dict[str, object]:
    if not raw_path.exists():
        raise FileNotFoundError(f"Match history not found: {raw_path}")

    summary: dict[str, object] = {
        "raw_path": str(raw_path),
    }

    RUNTIME_DATA_DIR.mkdir(parents=True, exist_ok=True)

    by_context, combined = load_preban_counts_from_raw(raw_path=raw_path)
    with PREBAN_STATS_PATH.open("wb") as handle:
        pickle.dump(_serialize_preban_counts(by_context, combined), handle)

    records = load_first_pick_records_from_raw(raw_path=raw_path)
    with FIRST_PICK_RECORDS_PATH.open("wb") as handle:
        pickle.dump(
            [
                {
                    "first_pick_side": record.first_pick_side,
                    "first_side_preban": record.first_side_preban,
                    "second_side_preban": record.second_side_preban,
                    "order_1_hero": record.order_1_hero,
                    "season": record.season,
                }
                for record in records
            ],
            handle,
        )

    final_ban_summary = refresh_final_ban_stats(raw_path=raw_path)
    final_ban_artifact = final_ban_summary["artifact"]
    evaluation_report = run_evaluation(raw_path=raw_path)

    summary.update(
        {
            "preban_stats_path": str(PREBAN_STATS_PATH),
            "first_pick_records_path": str(FIRST_PICK_RECORDS_PATH),
            "first_pick_record_count": len(records),
            "final_ban_stats_path": str(FINAL_BAN_STATS_PATH),
            "final_ban_decision_count": final_ban_artifact.get("decision_count", 0),
            "final_ban_label_coverage": final_ban_summary["label_coverage"],
            "final_ban_evaluation_path": str(FINAL_BAN_EVALUATION_PATH),
            "final_ban_evaluation_insufficient_data": evaluation_report.get("insufficient_data"),
        }
    )

    if not skip_reranker:
        summary.update(refresh_synergy_stats(raw_path=raw_path))
        summary.update(refresh_response_stats(raw_path=raw_path))

    if skip_appearance:
        return summary

    if not hero_details_path.exists():
        raise FileNotFoundError(f"Hero details not found: {hero_details_path}")

    appearance_summary = update_hero_details(
        raw_path=raw_path,
        hero_details_path=hero_details_path,
    )
    summary["hero_details_path"] = str(hero_details_path)
    summary.update(appearance_summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Rebuild preban/first-pick runtime artifacts, reranker CSV stats, "
            "and hero_details appearance_count from match history JSONL."
        )
    )
    parser.add_argument(
        "--raw-path",
        type=Path,
        default=DEFAULT_RAW_PATH,
        help=f"Match history JSONL (default: {DEFAULT_RAW_PATH})",
    )
    parser.add_argument(
        "--hero-details-path",
        type=Path,
        default=DEFAULT_HERO_DETAILS_PATH,
        help=f"Hero details CSV to update (default: {DEFAULT_HERO_DETAILS_PATH})",
    )
    parser.add_argument(
        "--skip-appearance",
        action="store_true",
        help="Skip hero_details appearance_count update.",
    )
    parser.add_argument(
        "--skip-reranker",
        action="store_true",
        help="Skip reranker synergy/response CSV regeneration.",
    )
    args = parser.parse_args()

    try:
        summary = refresh_match_derived_stats(
            raw_path=args.raw_path,
            hero_details_path=args.hero_details_path,
            skip_appearance=args.skip_appearance,
            skip_reranker=args.skip_reranker,
        )
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc

    print(f"Wrote {summary['preban_stats_path']}")
    print(
        f"Wrote {summary['first_pick_records_path']} "
        f"({summary['first_pick_record_count']} first-pick records)"
    )
    coverage = summary.get("final_ban_label_coverage") or {}
    print(
        f"Wrote {summary['final_ban_stats_path']} "
        f"({summary.get('final_ban_decision_count', 0)} labeled ban decisions, "
        f"label coverage {coverage.get('labeled_match_count', 0)}/{coverage.get('match_count', 0)})"
    )

    if args.skip_reranker:
        print("Skipped reranker synergy/response CSV update.")
    else:
        print(
            f"Wrote {summary['synergy_row_count']} synergy rows to {summary['synergy_stats_path']}"
        )
        print(
            f"Wrote {summary['position_synergy_row_count']} pick synergy rows to "
            f"{summary['position_synergy_stats_path']}"
        )
        print(
            f"Wrote {summary['response_row_count']} response rows to {summary['response_stats_path']}"
        )
        print(
            f"Wrote {summary['opening_response_row_count']} opening rows to "
            f"{summary['opening_response_stats_path']}"
        )

    if args.skip_appearance:
        print("Skipped hero_details appearance_count update.")
        return

    print(
        "Updated hero_details appearance stats: "
        f"{summary['detail_rows']} rows, "
        f"{summary['heroes_with_appearance']} heroes with appearance > 0, "
        f"{summary['total_pick_events']} pick events, "
        f"{summary['total_preban_events']} preban events."
    )


if __name__ == "__main__":
    main()
