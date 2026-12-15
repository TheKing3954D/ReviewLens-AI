# Research foundations

* [Sanh et al. (2019), DistilBERT](https://arxiv.org/abs/1910.01108) motivates the smaller contextual encoder.
* [Scaria et al. (2024), InstructABSA](https://aclanthology.org/2024.naacl-short.63/) motivates restaurant aspect extraction. The [author implementation](https://github.com/kevinscaria/InstructABSA) supplies the instruction design.
* [MiniLM sentence encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and [Grootendorst (2022), BERTopic](https://arxiv.org/abs/2203.05794) inform representation and class-based TF-IDF respectively.
* [Ribeiro et al. (2016), LIME](https://arxiv.org/abs/1602.04938) motivates local surrogates. [Lundberg and Lee (2017), SHAP](https://arxiv.org/abs/1705.07874) motivates signed additive attributions.
* [DeYoung et al. (2020), ERASER](https://aclanthology.org/2020.acl-main.408/) informs removal and retention diagnostics. [Hase and Bansal (2020)](https://aclanthology.org/2020.acl-main.491/) informs the proposed human simulation outcome.

The sampling rules, budgets and comparisons are ReviewLens design decisions.
