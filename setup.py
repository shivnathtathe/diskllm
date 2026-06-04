from setuptools import find_packages, setup


setup(
    name="diskllm",
    version="0.1.1",
    description="Ollama-style GGUF runner with SSD-backed llama.cpp KV cache",
    long_description=open("README.md", "r", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    packages=find_packages(),
    include_package_data=True,
    package_data={
        "diskllm": ["bin/windows/*"],
    },
    python_requires=">=3.10",
    install_requires=[],
    entry_points={
        "console_scripts": [
            "diskllm=diskllm.cli:main",
        ],
    },
)
