from collections.abc import Sized


def validate_prediction_count(documents, predictions):
    if len(predictions) != len(documents):
        raise ValueError(
            f"Got {len(predictions)} predictions for {len(documents)} documents; "
            "expected one prediction per document."
        )


def validated_inputs(documents, predictions):
    """Check the batch before scoring without consuming one-shot inputs twice."""
    if not isinstance(documents, Sized):
        documents = list(documents)
    if not isinstance(predictions, Sized):
        predictions = list(predictions)
    validate_prediction_count(documents, predictions)
    return documents, predictions
