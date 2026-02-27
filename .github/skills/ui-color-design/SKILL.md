---
name: ui-color-design
description: "UIのカラーセット・デザイン選定と適用。おしゃれ・モダン・配色変更・UI美化・カラーパレット・テーマ変更・色使い・デザインリニューアル。Use when: user asks for beautiful/modern/stylish UI, color scheme, theme, or design improvements."
argument-hint: "プロジェクトの雰囲気や好みのキーワード（例: 和モダン、ミニマル、ダーク、暖色系、クール）"
---

# UI カラーデザイン・スキル

## 目的

プロジェクトの性質・ユーザーの要望に応じて、**安易なデフォルト青紫を避け**、世界のデザイントレンドに基づいた最適なカラーパレットを選定・適用する。

## 重要な原則

### 絶対に避けること
- **青紫テンプレ禁止**: `#4f46e5`, `#7c3aed`, `#818cf8` 等のIndigo/Violet系をデフォルトで使わない
- **TailwindCSS のデフォルトIndigo/Violet をそのまま使わない**
- 「おしゃれ」と言われて反射的に青紫グラデーションにしない
- 同系色だけで構成しない（単調になる）

### 守ること
- プロジェクトの**文脈・用途・対象ユーザー**に合った配色を選ぶ
- **コントラスト比** WCAG AA 基準（通常テキスト 4.5:1、大テキスト 3:1）を確保する
- CSS変数（カスタムプロパティ）で一元管理し、ハードコードを避ける
- 色の変更は**すべてのハードコード値を漏れなく**置換する

## 手順

### Step 1: コンテキスト分析

プロジェクトのコードと既存UIを確認し、以下を特定する:

1. **プロジェクトの性質**: 何のためのアプリか（業務ツール / クリエイティブ / 和風 / テック系 etc.）
2. **既存の配色**: CSS変数・ハードコードされた色値を全て列挙
3. **ユーザーの要望キーワード**: おしゃれ / モダン / 落ち着いた / ポップ / 和風 etc.
4. **ターゲットユーザー**: 一般消費者 / 専門家 / 社内ツール etc.

### Step 2: カラーパレットカテゴリ選定

[カラーパレットリファレンス](./references/color-palettes.md) を参照し、コンテキストに最適なカテゴリを選ぶ。

**選定マトリクス:**

| プロジェクト性質 | 推奨カテゴリ |
|---|---|
| 日本文化・古典・和風 | Earth Warm / Japanese Modern |
| SaaS・ダッシュボード | Nordic Minimal / Sage & Stone |
| クリエイティブ・デザイン | Sunset Gradient / Botanical |
| 医療・ヘルスケア | Ocean Calm / Sage & Stone |
| EC・ショッピング | Sunset Gradient / Coffee & Cream |
| 開発ツール・テック系 | Nord-inspired Dark / Midnight Teal |
| 教育・子供向け | Playful Warm / Botanical |
| 金融・ビジネス | Nordic Minimal / Midnight Teal |
| フード・飲食 | Coffee & Cream / Earth Warm |
| ファッション | Monochrome Luxe / Blush Neutral |

### Step 3: パレット適用

1. **CSS変数を定義/更新** — `:root` にすべての色をCSS変数で設定
2. **ハードコード色の完全置換** — `rgba()`, `#hex`, グラデーション内の色をすべてgrep検索して漏れなく置換
3. **状態色の調整** — hover, active, disabled, focus 状態の色も統一感を保つ
4. **セマンティックカラー** — success/warning/danger/info もパレットに合わせて調和させる
5. **グラデーション** — パレット内の色同士でグラデーションを構成する（外部の色を混ぜない）

### Step 4: 一貫性チェック

以下を確認:
- [ ] CSS変数以外のハードコード色が残っていないか（grep で `#[0-9a-fA-F]` / `rgba` を検索）
- [ ] ホバー/アクティブ状態が自然な明暗変化になっているか
- [ ] テキストと背景のコントラスト比が十分か
- [ ] ダークモード対応が必要な場合、対応しているか
- [ ] ボーダー・シャドウ・プレースホルダー等の微妙な色も統一されているか

## CSS変数の標準構成

```css
:root {
  /* Primary */
  --primary: ;           /* メインアクションカラー */
  --primary-hover: ;     /* ホバー時（primaryより少し暗く） */
  --primary-light: ;     /* 薄い背景用 */

  /* Neutral */
  --bg: ;                /* ページ背景 */
  --card-bg: ;           /* カード・モーダル背景 */
  --text: ;              /* 本文テキスト */
  --text-muted: ;        /* 補助テキスト */
  --border: ;            /* ボーダー・区切り線 */

  /* Semantic */
  --success: ;           /* 成功 */
  --warning: ;           /* 警告 */
  --danger: ;            /* エラー・削除 */
  --info: ;              /* 情報 */

  /* Accent (optional) */
  --accent: ;            /* セカンダリアクセント */

  /* Utility */
  --radius: 12px;
  --shadow: ;
  --scan-color: ;        /* アニメーション用（primaryのalpha版） */
}
```

## 注意事項

- 色名ではなく**役割名**で変数を命名する（`--blue` ではなく `--primary`）
- グラデーションの `rgba()` 値もパレットに合わせて更新する
- SVGアイコンの `stroke` / `fill` が `currentColor` でない場合は個別に確認する
- `mix-blend-mode` を使用している箇所は色変更後に視認性を確認する
