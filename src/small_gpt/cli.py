import argparse

from .pretrained import load


def main():
    parser = argparse.ArgumentParser(description="Generate Shakespeare-style text.")
    parser.add_argument("prompt", nargs="?", default="ROMEO:")
    parser.add_argument("--tokens", type=int, default=500, help="characters to generate")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--weights", help="local folder with params.msgpack and config.json")
    args = parser.parse_args()
    model = load(args.weights)
    print(model.generate(args.prompt, args.tokens, args.temperature, args.top_k, args.seed))


if __name__ == "__main__":
    main()
