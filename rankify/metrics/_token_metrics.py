def average_token_scores(metric, data):
    """Aggregate the three scores returned by each token comparison together."""
    answers = metric.get_dataset_answer(data)
    f1, precision, recall = [], [], []
    for prediction, truths in zip(data.predictions, answers):
        scores = metric.token_level_scores(prediction, truths)
        f1.append(scores["f1"])
        precision.append(scores["precision"])
        recall.append(scores["recall"])

    def percentage(values):
        return sum(values) / len(values) * 100 if values else 0.0

    return {
        "f1_score": percentage(f1),
        "precision": percentage(precision),
        "recall": percentage(recall),
    }
