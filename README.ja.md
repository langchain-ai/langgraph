[English](README.md) | 日本語

<div align="center">
  <a href="https://www.langchain.com/langgraph">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset=".github/images/logo-dark.svg">
      <source media="(prefers-color-scheme: light)" srcset=".github/images/logo-light.svg">
      <img alt="LangGraph Logo" src=".github/images/logo-dark.svg" width="50%">
    </picture>
  </a>
</div>

<div align="center">
  <h3>ステートフルなエージェントを構築するための低レベルオーケストレーションフレームワーク。</h3>
</div>

<div align="center">
  <a href="https://opensource.org/licenses/MIT" target="_blank"><img src="https://img.shields.io/pypi/l/langgraph" alt="PyPI - License"></a>
  <a href="https://pypistats.org/packages/langgraph" target="_blank"><img src="https://img.shields.io/pepy/dt/langgraph" alt="PyPI - Downloads"></a>
  <a href="https://pypi.org/project/langgraph/" target="_blank"><img src="https://img.shields.io/pypi/v/langgraph.svg?label=%20" alt="Version"></a>
  <a href="https://x.com/langchain_oss" target="_blank"><img src="https://img.shields.io/twitter/url/https/twitter.com/langchain_oss.svg?style=social&label=Follow%20%40LangChain" alt="Twitter / X"></a>
</div>

<br>

Klarna、Replit、Elastic をはじめ、エージェントの未来を切り拓く企業から信頼されている LangGraph は、長時間実行されるステートフルなエージェントを構築・管理・デプロイするための低レベルオーケストレーションフレームワークです。

```bash
pip install -U langgraph
```

> [!TIP]
> エージェントをすばやく構築したい場合は、**[Deep Agents](https://docs.langchain.com/oss/python/deepagents/overview)** をご覧ください。これは LangGraph 上に構築された高レベルのパッケージで、計画を立て、サブエージェントを利用し、複雑なタスクのためにファイルシステムを活用できるエージェントを構築できます。

同等の JS/TS ライブラリについては、[LangGraph.js](https://github.com/langchain-ai/langgraphjs) と [JS ドキュメント](https://docs.langchain.com/oss/javascript/langgraph/overview) をご覧ください。

## LangGraph を使う理由

LangGraph は、あらゆる長時間実行のステートフルなワークフローやエージェントのための低レベルの基盤インフラを提供します:

- **[耐久性のある実行](https://docs.langchain.com/oss/python/langgraph/durable-execution)** — 障害をまたいで状態を保持し、長時間実行しながら、中断した正確な地点から自動的に再開できるエージェントを構築します。
- **[ヒューマン・イン・ザ・ループ](https://docs.langchain.com/oss/python/langgraph/interrupts)** — 実行中の任意のタイミングでエージェントの状態を検査・変更し、人間による監督をシームレスに組み込みます。
- **[包括的なメモリ](https://docs.langchain.com/oss/python/langgraph/memory)** — 継続的な推論のための短期ワーキングメモリと、セッションをまたいで保持される長期永続メモリの両方を備えた、真にステートフルなエージェントを作成します。
- **[LangSmith によるデバッグ](https://www.langchain.com/langsmith)** — 実行パスを追跡し、状態遷移を記録し、詳細なランタイムメトリクスを提供する可視化ツールにより、複雑なエージェントの動作を深く可視化します。
- **[本番環境に対応したデプロイ](https://docs.langchain.com/langsmith/deployments)** — ステートフルで長時間実行されるワークフロー特有の課題に対応するよう設計されたスケーラブルなインフラで、高度なエージェントシステムを安心してデプロイします。

> [!TIP]
> AI エージェントや LLM アプリケーションの開発、デバッグ、デプロイについては、[LangSmith](https://docs.langchain.com/langsmith/home) をご覧ください。

## LangGraph のエコシステム

LangGraph は単体でも使用できますが、あらゆる LangChain 製品ともシームレスに統合でき、エージェントを構築するための包括的なツール群を開発者に提供します。

LLM アプリケーションの開発を改善するには、LangGraph を次の製品と組み合わせてください:

- [Deep Agents](https://docs.langchain.com/oss/python/deepagents/overview) – 計画を立て、サブエージェントを利用し、複雑なタスクのためにファイルシステムを活用できるエージェントを構築します。
- [LangChain](https://docs.langchain.com/oss/python/langchain/overview) – LLM アプリケーション開発を効率化するための統合機能と組み合わせ可能なコンポーネントを提供します。
- [LangSmith](https://www.langchain.com/langsmith) – エージェントの評価と可観測性に役立ちます。パフォーマンスの低い LLM アプリの実行をデバッグし、エージェントの軌跡を評価し、本番環境での可視性を高め、時間の経過とともにパフォーマンスを改善します。
- [LangSmith Deployment](https://docs.langchain.com/langsmith/deployments) – 長時間実行されるステートフルなワークフロー向けに設計された専用のデプロイプラットフォームで、エージェントを簡単にデプロイ・スケールできます。チーム間でエージェントを発見、再利用、設定、共有し、[LangSmith Studio](https://docs.langchain.com/langsmith/studio) でのビジュアルプロトタイピングにより迅速に反復できます。

---

## ドキュメント

- [docs.langchain.com](https://docs.langchain.com/oss/python/langgraph/overview) – 概念の概要やガイドを含む包括的なドキュメント
- [reference.langchain.com/python/langgraph](https://reference.langchain.com/python/langgraph) – LangGraph パッケージの API リファレンスドキュメント
- [LangGraph クイックスタート](https://docs.langchain.com/oss/python/langgraph/quickstart) – LangGraph で構築を始める
- [Chat LangChain](https://chat.langchain.com/) – LangChain のドキュメントとチャットして質問する

**ディスカッション**: 技術的な質問、アイデア、フィードバックを共有するには、[LangChain Forum](https://forum.langchain.com) にアクセスしてください。

## その他のリソース

- **[ガイド](https://docs.langchain.com/oss/python/learn)** – ストリーミング、メモリと永続化の追加、設計パターン（分岐、サブグラフなど）といったトピックのための、すぐに使えるコードスニペット。
- **[LangChain Academy](https://academy.langchain.com/courses/intro-to-langgraph)** – 無料の体系的なコースで LangGraph の基礎を学びます。
- **[ケーススタディ](https://www.langchain.com/built-with-langgraph)** – 業界のリーダーがどのように LangGraph を使って AI アプリケーションを大規模に提供しているかを聞くことができます。
- [コントリビューションガイド](https://docs.langchain.com/oss/python/contributing/overview) – LangChain プロジェクトへの貢献方法と、初心者向けの課題（good first issues）を確認できます。
- [行動規範](https://github.com/langchain-ai/langchain/?tab=coc-ov-file) – コミュニティのガイドラインと参加基準。

---

## 謝辞

LangGraph は [Pregel](https://research.google/pubs/pub37252/) と [Apache Beam](https://beam.apache.org/) に触発されています。公開インターフェースは [NetworkX](https://networkx.org/documentation/latest/) から着想を得ています。LangGraph は LangChain のクリエイターである LangChain Inc によって構築されていますが、LangChain なしでも使用できます。
