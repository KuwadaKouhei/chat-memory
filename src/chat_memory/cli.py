"""CLI for chat-memory."""
from __future__ import annotations

import argparse
import sys

from .db import get_connection, get_stats, init_db, purge_old
from .search import hybrid_search


def cmd_search(args: argparse.Namespace) -> None:
    conn = get_connection()
    init_db(conn)
    results = hybrid_search(conn, args.query, limit=args.limit, project_filter=args.project)
    conn.close()

    if not results:
        print("該当する記憶が見つかりませんでした。")
        return

    for i, r in enumerate(results, 1):
        print(f"\n{'='*60}")
        print(f"[{i}] スコア: {r.score:.4f} | 日時: {r.created_at}")
        print(f"    FTS順位: {r.fts_rank or '-'} | Vec順位: {r.vec_rank or '-'}")
        print(f"    セッション: {r.session_id[:12]}... | プロジェクト: {r.project or '-'}")
        print(f"  Q: {r.role_user[:150]}")
        print(f"  A: {r.role_assistant[:200]}")
    print(f"\n{'='*60}")
    print(f"合計 {len(results)} 件")


def cmd_stats(args: argparse.Namespace) -> None:
    conn = get_connection()
    init_db(conn)
    stats = get_stats(conn)
    conn.close()

    print(f"記憶数: {stats['memory_count']}")
    print(f"セッション数: {stats['session_count']}")
    print(f"最古の記憶: {stats['oldest'] or 'なし'}")
    print(f"最新の記憶: {stats['newest'] or 'なし'}")


def cmd_purge(args: argparse.Namespace) -> None:
    conn = get_connection()
    init_db(conn)
    count = purge_old(conn, args.older_than, dry_run=args.dry_run)
    conn.close()

    if args.dry_run:
        print(f"削除対象: {count} 件 (ドライラン)")
    else:
        print(f"削除完了: {count} 件")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="chat-memory: Claude Code長期記憶システム"
    )
    subparsers = parser.add_subparsers(dest="command")

    # search
    sp_search = subparsers.add_parser("search", help="記憶をハイブリッド検索する")
    sp_search.add_argument("query", help="検索クエリ")
    sp_search.add_argument("-n", "--limit", type=int, default=5, help="返却件数")
    sp_search.add_argument("-p", "--project", help="プロジェクトパスでフィルタ")

    # stats
    subparsers.add_parser("stats", help="記憶の統計情報を表示")

    # purge
    sp_purge = subparsers.add_parser("purge", help="古い記憶を削除する")
    sp_purge.add_argument(
        "--older-than", type=int, default=180, help="指定日数以上前の記憶を削除"
    )
    sp_purge.add_argument("--dry-run", action="store_true", help="削除せずに対象を表示のみ")

    args = parser.parse_args()

    if args.command == "search":
        cmd_search(args)
    elif args.command == "stats":
        cmd_stats(args)
    elif args.command == "purge":
        cmd_purge(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
