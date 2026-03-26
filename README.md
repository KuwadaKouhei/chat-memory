# chat-memory

[sui-memory](https://zenn.dev/noprogllama/articles/7c24b2c2410213) をベースに開発した、Claude Code 向け長期記憶システムです。セッション終了時に会話を自動保存し、次の会話で関連する過去の記憶を自動検索・注入します。

## 特徴

- **完全自動**: Claude Code の Hook 機能で保存・検索が自動実行。手動操作は不要
- **日本語最適化**: Ruri v3-310m + FTS5 trigram による日本語ハイブリッド検索
- **外部依存なし**: SQLite 単一ファイルで完結。外部サーバー不要
- **トークン消費ゼロ**: 保存に LLM を使わない。ルールベースのチャンク分割
- **高速検索**: キーワード検索 + ベクトル検索の RRF 融合（約100ms）

## 動作の流れ

```
┌─────────────────── 保存（セッション終了時） ───────────────────┐
│                                                                 │
│  会話ログ → Q&Aチャンク分割 → 品質フィルタ → ベクトル化       │
│  → 重複排除 → SQLite に保存                                    │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────── 検索（プロンプト送信時） ───────────────────┐
│                                                                 │
│  プロンプト → キーワード検索 + ベクトル検索 → RRF融合          │
│  → 時間減衰 → リトリーバルブースト → プロジェクトブースト     │
│  → MMR多様性確保 → 適応的フィルタ → systemMessage注入         │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## セットアップ

### 必要環境

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- Claude Code

### インストール

#### グローバルインストール（推奨）

`uv tool install` を使うと、どのディレクトリからでも `chat-memory` コマンドを実行できます。

```bash
uv tool install /path/to/chat-memory
```

ソースコードを変更した場合は `--force` で再インストールしてください。

```bash
uv tool install /path/to/chat-memory --force
```

#### ローカルインストール

プロジェクトディレクトリ内でのみ使用する場合:

```bash
cd /path/to/chat-memory
uv sync
```

この場合、コマンド実行時に `uv run` が必要です（後述）。

#### 埋め込みモデルの自動ダウンロード

初回の検索・保存時に Ruri v3-310m モデル（約1.2GB）が自動ダウンロードされます。

### Claude Code の Hook 設定

`~/.claude/settings.json` に以下を追加してください。パスは環境に合わせて変更してください。

```json
{
  "hooks": {
    "Stop": [
      {
        "matcher": "",
        "hooks": [
          {
            "type": "command",
            "command": "bash /path/to/chat-memory/scripts/hook_stop.sh",
            "timeout": 120000
          }
        ]
      }
    ],
    "UserPromptSubmit": [
      {
        "matcher": "",
        "hooks": [
          {
            "type": "command",
            "command": "bash /path/to/chat-memory/scripts/hook_prompt.sh",
            "timeout": 30000
          }
        ]
      }
    ]
  }
}
```

> **Note:** Windows の場合、パスは `D:/Tools/chat-memory/scripts/hook_stop.sh` のようにスラッシュ区切りで指定してください。

設定後、Claude Code を再起動すれば自動的に動作を開始します。

## CLI コマンド

グローバルインストール済みの場合、どのディレクトリからでも直接実行できます。

```bash
# 記憶を検索
chat-memory search "検索クエリ" -n 5

# プロジェクトでフィルタして検索
chat-memory search "検索クエリ" -p /path/to/project

# 統計情報を表示
chat-memory stats

# 古い記憶を削除（180日以上前、dry-run で確認）
chat-memory purge --older-than 180 --dry-run

# 実際に削除
chat-memory purge --older-than 180
```

ローカルインストールの場合は `uv run` 経由で実行します:

```bash
uv run --project /path/to/chat-memory chat-memory search "検索クエリ"
uv run --project /path/to/chat-memory chat-memory stats
```

## アーキテクチャ

### プロジェクト構成

```
chat-memory/
├── pyproject.toml
├── FEATURES.md                 # オリジナル機能の詳細ドキュメント
├── scripts/
│   ├── hook_stop.sh            # Stop hook スクリプト
│   └── hook_prompt.sh          # UserPromptSubmit hook スクリプト
└── src/chat_memory/
    ├── config.py               # 全設定値
    ├── db.py                   # SQLite + sqlite-vec 操作
    ├── embedder.py             # Ruri v3 ベクトル化
    ├── parser.py               # JSONL → Q&Aチャンク解析
    ├── search.py               # ハイブリッド検索エンジン
    ├── cli.py                  # CLI ツール
    └── hooks/
        ├── on_stop.py          # 保存処理
        └── on_prompt.py        # 検索・注入処理
```

### 技術スタック

| コンポーネント | 技術 |
|---|---|
| データベース | SQLite（WAL モード） |
| キーワード検索 | FTS5 + trigram トークナイザ |
| ベクトル検索 | sqlite-vec（コサイン距離） |
| 埋め込みモデル | [cl-nagoya/ruri-v3-310m](https://huggingface.co/cl-nagoya/ruri-v3-310m)（1024次元） |
| 検索融合 | Reciprocal Rank Fusion（k=60） |
| パッケージ管理 | uv |

### データベーススキーマ

```sql
-- 記憶本体
memories (id, session_id, project, chunk_index, role_user, role_assistant,
          created_at, retrieval_count, last_retrieved_at)

-- キーワード検索インデックス（FTS5 trigram）
memories_fts (role_user, role_assistant)

-- ベクトル検索インデックス（sqlite-vec）
memories_vec (memory_id, embedding float[1024])

-- セッション管理（重複保存防止）
sessions (session_id, project, ended_at, chunk_count)
```

### 検索パイプライン

```
プロンプト
  ├→ FTS5 キーワード検索（上位50件）
  └→ ベクトル検索（上位50件）
        ↓
  RRF 融合（k=60）
        ↓
  時間減衰（半減期30日）
        ↓
  リトリーバルブースト（参照回数に応じたスコア加算）
        ↓
  プロジェクトブースト（同一プロジェクト ×1.5）
        ↓
  MMR（多様性と関連性のバランス、λ=0.7）
        ↓
  適応的フィルタ（スコア分布に基づき1〜5件を選択）
        ↓
  構造化 XML で systemMessage に注入
```

### 保存パイプライン

```
セッション終了
        ↓
  JSONL トランスクリプト解析
        ↓
  Q&A チャンク分割
        ↓
  品質フィルタ（挨拶・短文・エラーのみ応答を除外）
        ↓
  Ruri v3 でバッチベクトル化
        ↓
  セマンティック重複排除（類似度 > 0.92 をスキップ）
        ↓
  SQLite に保存
```

## 設定パラメータ

`src/chat_memory/config.py` で全パラメータを調整できます。

| パラメータ | デフォルト | 説明 |
|---|---|---|
| `model_name` | `cl-nagoya/ruri-v3-310m` | 埋め込みモデル |
| `rrf_k` | 60 | RRF 融合の定数 |
| `half_life_days` | 30.0 | 時間減衰の半減期（日） |
| `same_project_boost` | 1.5 | 同一プロジェクトのスコア倍率 |
| `dedup_similarity_threshold` | 0.92 | 重複判定のコサイン類似度閾値 |
| `mmr_lambda` | 0.7 | MMR の関連性-多様性バランス |
| `adaptive_max_results` | 5 | 注入する記憶の最大件数 |
| `adaptive_score_threshold_ratio` | 0.4 | 適応的フィルタの閾値比率 |
| `quality_min_user_length` | 30 | 品質フィルタのユーザーテキスト最小文字数 |
| `quality_min_assistant_length` | 50 | 品質フィルタのアシスタントテキスト最小文字数 |

全パラメータの一覧は [config.py](src/chat_memory/config.py) を参照してください。

## sui-memory との関係

本プロジェクトは [sui-memory](https://zenn.dev/noprogllama/articles/7c24b2c2410213) の設計思想とアーキテクチャをベースに開発しています。

### sui-memory から継承した基盤

| 項目 | 内容 |
|---|---|
| 全体設計 | Stop Hook で自動保存、UserPromptSubmit Hook で自動検索・注入 |
| チャンキング | LLM 不使用のルールベース Q&A ペア分割 |
| 埋め込みモデル | cl-nagoya/ruri-v3-310m（日本語特化、1024次元） |
| データベース | SQLite + sqlite-vec + FTS5 trigram |
| 検索アルゴリズム | FTS + Vector のハイブリッド検索、RRF 融合（k=60） |
| 時間減衰 | 半減期30日の指数減衰 |
| 設計原則 | 外部依存なし / トークン消費ゼロ / 手動操作なし |

### chat-memory で追加したオリジナル機能

sui-memory にはない独自機能を6つ追加しています。詳細は [FEATURES.md](FEATURES.md) を参照してください。

| 機能 | 概要 | sui-memory との違い |
|---|---|---|
| 適応的リトリーバル | スコア分布に応じて注入件数を1〜5件に動的調整 | sui-memory は固定3件 |
| 品質フィルタリング | 挨拶・短文・エラー応答を保存時に自動除外 | sui-memory はチャンク長のみでフィルタ |
| リトリーバルブースト | 頻繁に参照される記憶のスコアを加算し、時間減衰を補償 | sui-memory は時間減衰が一律適用 |
| セマンティック重複排除 | 保存時の類似度チェック + 検索時の MMR で多様性確保 | sui-memory は重複チェックなし |
| プロジェクト横断重み付け | 同一プロジェクトの記憶を優先しつつ他プロジェクトも取得 | sui-memory は全プロジェクト一律検索 |
| 構造化注入フォーマット | XML 形式で relevance / project / age を明示 | sui-memory はプレーンテキスト形式 |

## ライセンス

MIT
