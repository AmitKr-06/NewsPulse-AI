from setuptools import find_packages, setup

setup(
    name="newspulse-ai",
    packages=find_packages(),
    version="0.1.0",
    description=(
        "End-to-end financial news intelligence pipeline "
        "for named entity recognition, company entity linking, "
        "article-level sentiment, target-level sentiment, "
        "topic classification, and time-series forecasting."
    ),
    author="Amit Kumar",
    license="",
    install_requires=[
        "mlflow==3.18.2",
    ],
)
