"""Answer of a problem after its numbers were changed, worked out from the annotated steps of the solution.

Every step of a GSM8K solution is annotated as <<expression=value>>. The new numbers are put into the expressions
one step after another, so each later step uses the new value of the earlier one.
"""
import re

STEP = re.compile(r"<<([^=<>]+)=([^<>]+)>>")
INTEGER = re.compile(r"(?<![\d.,])\d+(?![\d.,]*\d)")
NUMBER = re.compile(r"\d+(?:\.\d+)?")


def evaluate(expression):
    if not re.fullmatch(r"[\d\s+\-*/().]+", expression):
        raise ValueError(expression)
    return eval(expression, {"__builtins__": {}}, {})


def changed_answer(question, solution, changed_question):
    old, new = INTEGER.findall(question), INTEGER.findall(changed_question)
    if len(old) != len(new):
        raise ValueError("the two questions do not contain the same number of numbers")
    given, steps = {float(a): float(b) for a, b in zip(old, new)}, []
    for expression, value in STEP.findall(solution):
        def replace(match):
            number = float(match.group())
            earlier = [n for o, n in steps if abs(o - number) < 1e-9]
            return repr(earlier[0] if earlier else given.get(number, number))
        steps.append((float(value.replace(",", "")), evaluate(NUMBER.sub(replace, expression))))
    final = float(re.search(r"####\s*(-?[\d.,]+)", solution).group(1).replace(",", ""))
    matching = [n for o, n in steps if abs(o - final) < 1e-9]
    if not matching:
        raise ValueError("the final answer is not the value of a step")
    return matching[-1]
