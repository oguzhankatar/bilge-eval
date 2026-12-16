"""Seven embedding models on 15 Turkish tasks of MTEB, and five of them again with ASCII input.

    python -m evaluation.run_embeddings --model bilge_embedding_1b

Output: <out>/embeddings/<model>.csv
"""
import os

from .common import ASCII, MODELS, arguments, write_csv

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
TASKS = ["TurkishMovieSentimentClassification.v2", "TurkishProductSentimentClassification.v2",
         "TurkishConstitutionalCourtViolation", "MassiveIntentClassification", "MassiveScenarioClassification",
         "MultilingualSentimentClassification", "SIB200Classification.v3", "SIB200ClusteringS2S", "XNLI", "STS22.v2",
         "TurHistQuadRetrieval", "XQuADRetrieval", "BelebeleRetrieval", "WebFAQRetrieval", "MKQARetrieval"]
ASCII_TASKS = ["TurkishProductSentimentClassification.v2", "STS22.v2", "TurHistQuadRetrieval", "XQuADRetrieval",
               "BelebeleRetrieval"]
TEXT_COLUMNS = ("text", "title", "sentence1", "sentence2")


def load(key):
    import mteb
    info = MODELS[key]
    if key == "bilge_embedding_1b":  # not registered in MTEB: use the prompts stored with the model
        import torch
        from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(info["hf"], revision=info["commit"], trust_remote_code=True, device="cuda",
                                    model_kwargs={"dtype": torch.bfloat16})
        p = dict(model.prompts)
        return SentenceTransformerEncoderWrapper(model, model_prompts={
            **p, "Classification": p["classification"], "MultilabelClassification": p["classification"],
            "Clustering": p["clustering"], "STS": p["sts"], "PairClassification": p["sts"]})
    if key == "turkish_e5_large":  # trained from multilingual-e5-large-instruct: same loader and instructions
        base = mteb.get_model_meta("intfloat/multilingual-e5-large-instruct")
        return base.loader(model_name=info["hf"], revision=info["commit"], device="cuda", **base.loader_kwargs)
    return mteb.get_model(info["hf"])


def to_ascii(data):
    """The same data with ASCII letters in every text column; ids, labels and relevance lists are not changed."""
    import datasets
    if isinstance(data, datasets.DatasetDict):
        return datasets.DatasetDict({k: to_ascii(v) for k, v in data.items()})
    if isinstance(data, datasets.Dataset):
        columns = [c for c in data.column_names if c in TEXT_COLUMNS]
        return data.map(lambda row: {c: row[c].translate(ASCII) if isinstance(row[c], str) else row[c]
                                     for c in columns})
    if isinstance(data, dict):
        return {k: v if k == "relevant_docs" else to_ascii(v) for k, v in data.items()}
    return data


def evaluate(model, task):
    """(type, {split: scores}); the batch is made smaller if a task with long documents does not fit in memory."""
    import mteb
    import torch
    for batch in (32, 4, 1):
        try:
            result = mteb.evaluate(model, task, cache=None, encode_kwargs={"batch_size": batch}, raise_error=True)
            return {split: [s["main_score"] for s in scores]
                    for split, scores in result.task_results[0].scores.items()}
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if batch == 1:
                raise


def main():
    a = arguments(__doc__, "emb")
    import mteb
    model, rows = load(a.model), []
    for label, names in (("clean", TASKS[:a.limit]), ("ascii", ASCII_TASKS[:a.limit])):
        for task in mteb.get_tasks(tasks=names, languages=["tur"], exclusive_language_filter=True):
            if label == "ascii":
                task.load_data()
                task.dataset = to_ascii(task.dataset)
                task.load_data = lambda *args, **kwargs: None
            for split, scores in evaluate(model, task).items():
                rows += [[a.model, task.metadata.name, task.metadata.type, label, split, repr(s)] for s in scores]
            write_csv(a.out / "embeddings" / (a.model + ".csv"), ["model", "task", "type", "input", "split", "score"],
                      rows)


if __name__ == "__main__":
    main()
