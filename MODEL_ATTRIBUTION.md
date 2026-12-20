# ContractLens — data and model attribution

## Data

- LEDGAR: Don Tuggener, Pius von Däniken, Thomas Peetz, and Mark Cieliebak (2020), [LEDGAR: A Large-Scale Multi-label Corpus for Text Classification of Legal Provisions in Contracts](https://aclanthology.org/2020.lrec-1.155/).
- LexGLUE: Ilias Chalkidis, Abhik Jana, Dirk Hartung, Michael Bommarito, Ion Androutsopoulos, Daniel Katz, and Nikolaos Aletras (2022), [LexGLUE: A Benchmark Dataset for Legal Language Understanding in English](https://aclanthology.org/2022.acl-long.297/).
- [LexGLUE dataset card](https://huggingface.co/datasets/coastalcph/lex_glue) lists the [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/). ContractLens selects 16 classes and removes exact-text overlaps, conflicting labels and duplicates as documented in Notebooks 01 and 06. No confidential company documents are used.
- The 80 synthetic clauses were generated with ChatGPT; their provenance and experimental use are described in Notebook 05.

## Models

- [BERT base uncased](https://huggingface.co/google-bert/bert-base-uncased): Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova (2019), [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://doi.org/10.18653/v1/N19-1423). Used in the research comparisons; its fine-tuned weights are not included in the demonstration archive.
- [LEGAL-BERT base uncased](https://huggingface.co/nlpaueb/legal-bert-base-uncased): Ilias Chalkidis, Manos Fergadiotis, Prodromos Malakasiotis, Nikolaos Aletras, and Ion Androutsopoulos (2020), [LEGAL-BERT: The Muppets straight out of law school](https://doi.org/10.18653/v1/2020.findings-emnlp.261). The upstream model card lists [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The checkpoint was adapted through supervised fine-tuning and a new 16-class classification head. The adapted LEGAL-BERT checkpoint and accompanying adapted tokenizer materials are distributed under CC BY-SA 4.0, subject to applicable upstream notices. This attribution does not apply a blanket license to unrelated repository source code.
- Balanced LR is a TF-IDF logistic regression model fitted on the selected LEDGAR training data. Its implementation and settings are documented in Notebook 02.

## Frozen demonstration archive

The demonstration archive includes the two trained classifiers and supporting configuration and results. Keep the original archive unchanged so that the restoration script can verify the recorded digest:

`c72d9433a78a3c3befe88e7e16ecd0573854a3a250bb672235195aad9d7d9aab`

Academic research prototype; not legal advice. Model predictions require human review.
