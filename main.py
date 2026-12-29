import argparse
from importlib import import_module

from config import config


def parse_model(argv=None):
    aliases = {model.alias: name for name, model in config.models.items()}
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='Модели:\n' + '\n'.join(
            f'  {alias:<10} {name}' for alias, name in aliases.items()
        ),
    )
    parser.add_argument(
        '-m', '--model',
        metavar='MODEL',
        choices=[*aliases, *config.models],
        required=True,
    )
    args = parser.parse_args(argv)
    return aliases.get(args.model, args.model)


def main(model_name):
    module = import_module(config.models[model_name].get('module', 'models'))
    return module.run(model_name)


if __name__ == '__main__':
    main(parse_model())
