"""Observe identical Arda expressions under two host numeric locales."""

import locale

from arda import ArdaError, VM


EXPRESSIONS = (
    ("count", "len([1,5])"),
    ("first", "[1,5][0]"),
    ("decimal", "1.5"),
    ("text", "str(float(3)/2)"),
)


def main():
    previous_locale = locale.setlocale(locale.LC_NUMERIC)
    try:
        for name in ("C", "de_DE.utf8"):
            locale.setlocale(locale.LC_NUMERIC, name)
            print(f"{name} decimal point {locale.localeconv()['decimal_point']!r}")
            with VM() as vm:
                for label, expression in EXPRESSIONS:
                    try:
                        vm.eval(f"let {label} = {expression}")
                    except ArdaError as issue:
                        print(f"{label} {issue.code} {issue}")
                        continue
                    with vm.get(label) as value:
                        print(f"{label} {value.scalar()!r}")
    finally:
        locale.setlocale(locale.LC_NUMERIC, previous_locale)


if __name__ == "__main__":
    main()
