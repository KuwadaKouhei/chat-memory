# chat-memory オリジナル機能

sui-memory をベースに追加された chat-memory 独自の機能群。

---

## 1. 適応的リトリーバル (Adaptive Retrieval)

**ファイル:** `src/chat_memory/hooks/on_prompt.py`

固定 top-3 ではなく、スコア分布に応じて注入件数を 1〜5 件の間で動的に調整する。

### 仕組み

- 検索結果の最高スコアに対して閾値比率（デフォルト: 40%）を適用
- 閾値を下回る記憶は除外
- 最小 1 件、最大 5 件の範囲内でクリップ

### 設定 (`config.py`)

| パラメータ | デフォルト | 説明 |
|---|---|---|
| `adaptive_max_results` | 5 | 最大注入件数 |
| `adaptive_min_results` | 1 | 最小注入件数 |
| `adaptive_score_threshold_ratio` | 0.4 | 最高スコアに対する閾値比率 |

---

## 2. メモリ品質フィルタリング (Quality Gate)

**ファイル:** `src/chat_memory/parser.py`

保存時に低品質な Q&A チャンクを自動的に除外する。

### フィルタ条件

- ユーザーテキスト 30 文字未満、またはアシスタントテキスト 50 文字未満
- 挨拶パターン（「こんにちは」「ありがとう」「hello」「yes」「ok」等）
- エラーメッセージのみの短い応答（100 文字未満）

### 設定 (`config.py`)

| パラメータ | デフォルト | 説明 |
|---|---|---|
| `quality_min_user_length` | 30 | ユーザーテキスト最小文字数 |
| `quality_min_assistant_length` | 50 | アシスタントテキスト最小文字数 |

---

## 3. リトリーバルフィードバック (Retrieval Boosting)

**ファイル:** `src/chat_memory/search.py`, `src/chat_memory/db.py`, `src/chat_memory/hooks/on_prompt.py`

検索で返された記憶の参照回数を追跡し、頻繁に活用される記憶のスコアをブーストする。

### 仕組み

- `memories` テーブルに `retrieval_count` と `last_retrieved_at` カラムを追加
- 記憶が検索結果として返されるたびに `retrieval_count` をインクリメント
- スコア計算時に `boost = 1 + log(1 + retrieval_count) * 0.1` を乗算
- 古くても頻繁に参照される重要な記憶（設計方針等）の時間減衰を補償

### DBスキーマ変更

```sql
ALTER TABLE memories ADD COLUMN retrieval_count INTEGER NOT NULL DEFAULT 0;
ALTER TABLE memories ADD COLUMN last_retrieved_at TEXT;
```

既存 DB は `init_db()` 実行時に自動マイグレーションされる。

### 設定 (`config.py`)

| パラメータ | デフォルト | 説明 |
|---|---|---|
| `retrieval_boost_enabled` | `True` | ブースト機能の有効/無効 |

---

## 4. セマンティック重複排除 (Semantic Deduplication)

**ファイル:** `src/chat_memory/hooks/on_stop.py` (保存時), `src/chat_memory/search.py` (検索時 MMR)

### 保存時の重複排除

新しいチャンクの埋め込みベクトルを既存メモリと比較し、コサイン類似度が閾値（デフォルト: 0.92）を超える場合は保存をスキップする。

### 検索時の MMR (Maximal Marginal Relevance)

検索結果に対して MMR アルゴリズムを適用し、関連性と多様性のバランスを取る。

```
MMR_score = λ * relevance - (1 - λ) * max_similarity_to_selected
```

- λ = 0.7: 関連性 70%、多様性 30% のバランス
- ベクトル検索のランク距離を類似度プロキシとして使用

### 設定 (`config.py`)

| パラメータ | デフォルト | 説明 |
|---|---|---|
| `dedup_similarity_threshold` | 0.92 | 重複判定のコサイン類似度閾値 |
| `mmr_lambda` | 0.7 | MMR の関連性-多様性トレードオフ (1.0=関連性のみ) |

---

## 5. プロジェクト横断コンテキスト重み付け (Cross-Project Relevance)

**ファイル:** `src/chat_memory/search.py`, `src/chat_memory/hooks/on_prompt.py`

同一プロジェクトの記憶にボーナススコアを付与しつつ、他プロジェクトの関連記憶も取得する。

### 仕組み

- `hybrid_search()` に `current_project` パラメータを追加
- 検索時にプロンプトの `cwd` を渡す
- 同一プロジェクトの記憶にスコア × 1.5 のボーナスを適用
- 他プロジェクトの記憶はフィルタせず、そのまま返す

### 設定 (`config.py`)

| パラメータ | デフォルト | 説明 |
|---|---|---|
| `same_project_boost` | 1.5 | 同一プロジェクト記憶のスコア倍率 |

---

## 6. 構造化注入フォーマット (Structured Injection)

**ファイル:** `src/chat_memory/hooks/on_prompt.py`

記憶の注入フォーマットを XML 構造化し、LLM が活用しやすくする。

### 改善前

```
--- 記憶 1 (スコア: 0.82, 日時: 2026-03-20) ---
Q: ユーザーの質問...
A: アシスタントの回答...
```

### 改善後

```xml
<past_memory relevance="high" project="chat-memory" age="6d">
<context>ユーザーの質問（スコアに応じて表示量が動的に変化）</context>
<resolution>アシスタントの回答（スコアに応じて表示量が動的に変化）</resolution>
</past_memory>
```

### 特徴

- **relevance 属性**: スコア比率で `high` / `medium` / `low` を自動分類
- **project 属性**: 記憶がどのプロジェクト由来か明示
- **age 属性**: `today`, `1d`, `30d` のような人間可読な経過日数
- **動的テキスト制限**: 高スコアの記憶はより長いテキストを表示（0.5x〜1.5x のスケール）

---

## 検索パイプライン全体像

```
ユーザーのプロンプト
    |
    v
[1] FTS5 キーワード検索 (trigram, 上位50件)
[2] ベクトル検索 (Ruri v3-310m, 上位50件)
    |
    v
[3] RRF 融合 (k=60)
    |
    v
[4] 時間減衰 (半減期30日)          ... 既存
    |
    v
[5] リトリーバルブースト             ... NEW (提案3)
    |
    v
[6] プロジェクトブースト (同一PJ x1.5) ... NEW (提案5)
    |
    v
[7] MMR で多様性確保 (λ=0.7)       ... NEW (提案4)
    |
    v
[8] 適応的フィルタリング (1〜5件)    ... NEW (提案1)
    |
    v
[9] リトリーバル回数記録             ... NEW (提案3)
    |
    v
[10] 構造化 XML で systemMessage 注入 ... NEW (提案6)
```

## 保存パイプライン全体像

```
セッション終了 (Stop hook)
    |
    v
[1] JSONL トランスクリプト解析
    |
    v
[2] Q&A チャンク分割
    |
    v
[3] 品質フィルタリング               ... NEW (提案2)
    |
    v
[4] 埋め込みベクトル生成 (Ruri v3)
    |
    v
[5] セマンティック重複排除            ... NEW (提案4)
    |
    v
[6] SQLite に保存
```
