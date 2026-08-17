import os

from dotenv import load_dotenv

load_dotenv()


def main() -> None:
    print("Hello from ai-langchain-project!")
    print("NVIDIA_API_KEY:", os.getenv("NVIDIA_API_KEY"))


if __name__ == "__main__":
    main()
