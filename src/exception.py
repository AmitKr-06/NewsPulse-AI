import sys
import traceback
from typing import Optional, Type

from src.logger import get_logger

logger = get_logger(__name__)


# ERROR MESSAGE FORMATTING
def error_message_detail(error: BaseException, error_detail=sys) -> str:
    """
    Build a readable error message containing the source file,
    line number, function name, and original exception.

    If no active traceback exists, return a fallback message.
    """

    error_type = type(error).__name__
    error_text = str(error)

    try:
        _, _, exc_tb = error_detail.exc_info()

    except (AttributeError, TypeError):
        exc_tb = getattr(error, "__traceback__", None)

    if exc_tb is None:
        exc_tb = getattr(error, "__traceback__", None)

    if exc_tb is None:
        return f"{error_type}: {error_text}"

    frames = traceback.extract_tb(exc_tb)

    if not frames:
        return f"{error_type}: {error_text}"

    last_frame = frames[-1]

    return (f"Error in file [{last_frame.filename}] " f"at line [{last_frame.lineno}] " 
            f"in function [{last_frame.name}]: " f"{error_type}: {error_text}")


# BASE PROJECT EXCEPTION

class NewsPulseError(Exception):
    """Base exception for the NewsPulse-AI project."""
    def __init__(self, error_message: str, error_detail=sys) -> None:
        self.error_message = str(error_message)
        self.error_detail = error_detail

        super().__init__(self.error_message)

    def __str__(self) -> str:
        return self.error_message

# CONFIGURATION AND ARTIFACT ERRORS
class ConfigError(NewsPulseError): """Invalid or incomplete project configuration."""
class ArtifactNotFoundError(NewsPulseError): """Required model or configuration artifact is missing."""
class ChecksumMismatchError(NewsPulseError): """Artifact checksum does not match the expected value."""

# DATA ERRORS
class DataError(NewsPulseError): """General data processing error."""
class DatasetNotFoundError(DataError): """Required dataset could not be found."""
class InvalidArticleError(DataError): """Article input is invalid or incomplete."""
class LabelError(DataError): """Invalid or inconsistent label information."""


# NLP AND ENTITY ERRORS
class NLPError(NewsPulseError): """General NLP processing error."""
class PreprocessingError(NLPError): """Text preprocessing failed."""
class EntityExtractionError(NLPError): """Named entity extraction failed."""
class EntityLinkingError(NLPError): """Company entity linking failed."""
class SentimentAnalysisError(NLPError): """Sentiment analysis failed."""
class TopicClassificationError(NLPError): """Topic classification failed."""


# MODEL ERRORS
class ModelError(NewsPulseError): """General model-related error."""
class ModelLoadError(ModelError): """A model could not be loaded."""
class InferenceError(ModelError): """Model inference failed."""
class EmptyPredictionError(InferenceError): """Model returned no usable predictions."""


# FORECASTING ERRORS
class ForecastingError(NewsPulseError): """General forecasting error."""
class ForecastDataError(ForecastingError): """Forecasting input data is invalid or insufficient."""
class ForecastModelError(ForecastingError): """Forecast model execution failed."""


# DATABASE ERRORS
class DatabaseError(NewsPulseError): """General database operation failed."""
class DatabaseConnectionError(DatabaseError): """Could not connect to PostgreSQL."""
class DatabaseTransactionError(DatabaseError): """Database transaction failed."""


# PIPELINE ERRORS
class PipelineError(NewsPulseError): """General NewsPulse analysis pipeline error."""


# VALIDATION ERRORS
class ValidationError(NewsPulseError): """Input or output validation failed."""
class ContractViolationError(ConfigError): """Configuration disagrees with a frozen project contract."""


# ERROR WRAPPING
def wrap_error(error: BaseException, exc_class: Type[NewsPulseError] = NewsPulseError, message: Optional[str] = None, error_detail=sys) -> NewsPulseError:
    """
    Convert an existing exception into a project-specific exception.

    The original exception should be retained as the cause when raised
    using `raise ... from error`.
    """

    if (not isinstance(exc_class, type) or not issubclass(exc_class, NewsPulseError)):
        raise TypeError("exc_class must be a NewsPulseError subclass.")

    detail = error_message_detail(error, error_detail)

    if message:
        formatted_message = f"{message}: {detail}"
    else:
        formatted_message = detail

    return exc_class(formatted_message)
