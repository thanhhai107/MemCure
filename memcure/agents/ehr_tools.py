"""Bounded EHRAgent Python cells over read-only tables; no general host Python API."""

import ast
import contextlib
import io
import importlib
import json
import math
import os
import re
import sqlite3
import string
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

from memcure.benchmarks.ehr import TABLES


MEMORY_LIMIT_BYTES = 4 * 1024 ** 3


def limit_memory(limit=MEMORY_LIMIT_BYTES):
    """Cap this process's memory: a Windows job object, RLIMIT_AS elsewhere."""
    if sys.platform != "win32":
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        return
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", Basic), ("IoInfo", ctypes.c_uint64 * 6),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    job = kernel32.CreateJobObjectW(None, None)
    info = Extended()
    info.BasicLimitInformation.LimitFlags = 0x100
    info.ProcessMemoryLimit = limit
    if not job or not kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))             or not kernel32.AssignProcessToJobObject(job, kernel32.GetCurrentProcess()):
        raise OSError(ctypes.get_last_error(), "Cannot cap the cell process memory")


def _format(value, *args, **kwargs):
    if not isinstance(value, str):
        raise ValueError("format requires a string")
    for _, field, spec, _ in string.Formatter().parse(value):
        if field is not None and (field and not field.isdecimal() and field not in kwargs
                                  or any(c in (field or "") for c in ".[") or "{" in spec):
            raise ValueError("Only simple replacement fields are supported")
    return value.format(*args, **kwargs)


IMPORTABLE = {"datetime": {"datetime", "timedelta", "date", "time"},
              "collections": {"Counter", "defaultdict", "OrderedDict", "deque"},
              "math": {"floor", "ceil", "sqrt", "log", "log10", "exp", "fabs", "isclose", "inf", "pi"},
              "statistics": {"mean", "median", "mode", "stdev", "pstdev"},
              "itertools": {"chain", "groupby", "combinations", "product", "islice", "accumulate"},
              "functools": {"reduce"}, "re": {"search", "match", "fullmatch", "findall", "sub", "split"}}


class Cell(ast.NodeTransformer):
    """Allow ordinary Python over the table tools (control flow, try/except, functions,
    lambdas, pure standard-library imports, public methods of values), not filesystem,
    network or process APIs, object introspection or private names.

    The source executes cells with the full interpreter; until 2026-11-11 this validator
    also rejected try/except, lambdas, collections imports and common methods (get, sort,
    items, year, date, startswith), which blocked 82% of MIMIC-III pilot cells."""

    denied = (ast.AsyncFunctionDef, ast.ClassDef, ast.With, ast.AsyncWith, ast.Delete, ast.Global,
              ast.Nonlocal, ast.Yield, ast.YieldFrom, ast.Await, ast.Match)
    attributes = {"days", "seconds", "microseconds", "total_seconds", "strptime", "strftime", "isoformat",
                  "year", "month", "day", "hour", "minute", "second", "weekday", "date", "time", "now", "today",
                  "fromisoformat", "timestamp", "append", "extend", "insert", "pop", "remove", "sort", "reverse",
                  "split", "rsplit", "splitlines", "strip", "lstrip", "rstrip", "lower", "upper", "title",
                  "capitalize", "replace", "join", "count", "index", "find", "rfind", "startswith", "endswith",
                  "isdigit", "isnumeric", "isalpha", "zfill", "get", "items", "keys", "values", "update",
                  "setdefault", "add", "discard", "union", "intersection", "difference", "most_common",
                  "sum", "mean", "median", "min", "max", "std", "unique", "nunique", "isin", "tolist", "to_list",
                  "head", "tail", "sort_values", "drop_duplicates", "dropna", "fillna", "astype", "iloc", "loc",
                  "columns", "shape", "empty", "size", "groupby", "notna", "isna",
                  "str", "dt", "contains", "match", "group", "groups", "findall", "search", "sub",
                  "floor", "ceil", "sqrt", "log", "exp"} | set().union(*IMPORTABLE.values())

    def generic_visit(self, node):
        if isinstance(node, self.denied):
            raise ValueError("Unsupported Python cell construct")
        return super().generic_visit(node)

    def visit_Name(self, node):
        if node.id.startswith("__"):
            raise ValueError("Private Python names are unavailable")
        return node

    def visit_Import(self, node):
        if any(alias.name not in IMPORTABLE or (alias.asname or "").startswith("__") for alias in node.names):
            raise ValueError("Only pure standard-library imports (datetime, collections, math, statistics, "
                             "itertools, functools, re) are supported")
        return [ast.copy_location(ast.Assign([ast.Name(alias.asname or alias.name, ast.Store())],
                                             ast.Name(f"module_{alias.name}", ast.Load())), node) for alias in node.names]

    def visit_ImportFrom(self, node):
        allowed = IMPORTABLE.get(node.module, ())
        if node.level or node.module not in IMPORTABLE or any(
                alias.name == "*" or alias.name.startswith("_") or (alias.asname or "").startswith("__")
                or alias.name not in allowed for alias in node.names):
            raise ValueError("Only pure standard-library imports (datetime, collections, math, statistics, "
                             "itertools, functools, re) are supported")
        return [ast.copy_location(ast.Assign([ast.Name(alias.asname or alias.name, ast.Store())],
                                             ast.Name(f"module_{node.module}_{alias.name}", ast.Load())), node)
                for alias in node.names]

    def visit_Call(self, node):
        if isinstance(node.func, ast.Attribute) and node.func.attr == "format":
            return ast.copy_location(ast.Call(ast.Name("format_text", ast.Load()),
                [self.visit(node.func.value), *[self.visit(arg) for arg in node.args]],
                [self.visit(arg) for arg in node.keywords]), node)
        return self.generic_visit(node)

    def visit_Constant(self, node):
        if isinstance(node.value, str) and "__" in node.value:
            raise ValueError("Private Python names are unavailable")
        return node

    def visit_Attribute(self, node):
        if node.attr not in self.attributes or not isinstance(node.ctx, ast.Load):
            raise ValueError("Unsupported Python attribute")
        return self.generic_visit(node)


def _table_tool(function):
    def checked(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except Exception as error:
            if type(error) is Exception:
                raise ValueError(str(error)) from None
            raise
    return checked


def _datetime_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name not in {"_strptime", "time"}:
        raise ImportError("Only datetime internals are available")
    return importlib.import_module(name)


def run_cell(request):
    import Levenshtein
    import pandas as pd

    dataset, root = request["dataset"], Path(request["data_root"])
    code = request["cell"]
    tree = Cell().visit(ast.parse(code))
    ast.fix_missing_locations(tree)
    database = root / dataset / "database" / f"{dataset}.db"
    connection = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    connection.create_function("current_time", 0, lambda: request["current_time"], deterministic=True)
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_RECURSIVE}
    connection.set_authorizer(lambda action, a, b, db, caller:
        sqlite3.SQLITE_OK if action in allowed or action == sqlite3.SQLITE_FUNCTION
        and (b or "").lower() not in {"load_extension", "writefile", "readfile"} else sqlite3.SQLITE_DENY)
    deadline = time.monotonic() + request["timeout_seconds"]
    connection.set_progress_handler(lambda: int(time.monotonic() > deadline), 10000)
    def expire():
        print(json.dumps({"status": "error", "error": "Python cell failed or exceeded its execution deadline."}),
              file=sys.__stdout__, flush=True)
        os._exit(0)
    watchdog = threading.Timer(request["timeout_seconds"], expire)
    watchdog.daemon = True
    watchdog.start()
    try:
        toolkit = {"pd": pd, "re": re, "Levenshtein": Levenshtein}
        source = ast.parse(Path(request["toolkit_path"]).read_text(encoding="utf-8"))
        functions = [node for node in source.body if isinstance(node, ast.FunctionDef)
                     and node.name in {"data_filter", "get_value"}]
        if len(functions) != 2:
            raise ValueError("Pinned EHRAgent toolkit is incomplete")
        exec(compile(ast.Module(functions, type_ignores=[]), "ehragent_toolkit", "exec"), toolkit)

        def load(table):
            names = {name.lower(): name for name in TABLES[dataset]}
            if not isinstance(table, str) or table.lower() not in names:
                raise ValueError("Unknown EHR table")
            return pd.read_csv(root / dataset / "database" / f"{names[table.lower()]}.csv")

        def simulate_delete(table):
            data = load(table)
            request.setdefault("_simulated_actions", []).append({"action": "DeleteDB", "table": table})
            return data.iloc[0:0].copy()

        def sql(query):
            if not isinstance(query, str):
                raise ValueError("SQL query must be text")
            cursor = connection.execute(query)
            rows = cursor.fetchmany(request["max_rows"] + 1)
            if len(rows) > request["max_rows"]:
                raise ValueError("SQL result row limit exceeded")
            return rows

        def calendar(duration):
            if not isinstance(duration, str):
                raise ValueError("Calendar duration must be text")
            return connection.execute("SELECT datetime(?, ?)", (request["current_time"], duration)).fetchone()[0]

        def calculate(formula):
            expression = ast.parse(str(formula), mode="eval")
            permitted = (ast.Expression, ast.Constant, ast.BinOp, ast.UnaryOp,
                         ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.USub, ast.UAdd)
            if any(not isinstance(node, permitted) for node in ast.walk(expression)):
                raise ValueError("Calculate supports arithmetic expressions only")
            return eval(compile(expression, "formula", "eval"), {"__builtins__": {}})

        names = {"__import__": _datetime_import, "len": len, "str": str, "int": int, "float": float, "bool": bool,
                 "list": list, "tuple": tuple, "dict": dict, "set": set, "sum": sum,
                 "min": min, "max": max, "abs": abs, "round": round, "sorted": sorted,
                 "range": range, "enumerate": enumerate, "zip": zip, "any": any, "all": all,
                 "print": print, "isinstance": isinstance, "type": type, "map": map, "filter": filter,
                 "reversed": reversed, "Exception": Exception, "ValueError": ValueError,
                 "KeyError": KeyError, "IndexError": IndexError, "TypeError": TypeError,
                 "ZeroDivisionError": ZeroDivisionError, "AttributeError": AttributeError,
                 "StopIteration": StopIteration, "repr": repr, "divmod": divmod, "next": next, "iter": iter}
        modules = {name: importlib.import_module(name) for name in IMPORTABLE}
        bound = {f"module_{module}_{name}": getattr(modules[module], name)
                 for module, allowed in IMPORTABLE.items()
                 for name in allowed}
        namespace = {"__builtins__": names, **modules, **bound, **{f"module_{n}": m for n, m in modules.items()},
                     "LoadDB": load, "FilterDB": _table_tool(toolkit["data_filter"]),
                     "GetValue": _table_tool(toolkit["get_value"]), "SQLInterpreter": sql, "Calendar": calendar,
                     "Calculate": calculate, "DeleteDB": simulate_delete,
                     "datetime": datetime, "timedelta": timedelta,
                     "format_text": _format}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(tree, "ehragent_cell", "exec"), namespace)
        if "answer" not in namespace:
            raise ValueError("Save the result in the variable answer")
        answer = str(namespace["answer"])
        if not answer.strip() or len(answer) > request["output_char_limit"]:
            raise ValueError("Answer is empty or exceeds the output limit")
        return {"status": "ok", "answer": answer, **({"simulated_actions": request["_simulated_actions"]}
                if request.get("_simulated_actions") else {})}
    finally:
        watchdog.cancel()
        connection.close()


def main():
    limit_memory()
    request = {}
    try:
        request = json.load(sys.stdin)
        if not math.isfinite(request["timeout_seconds"]) or request["timeout_seconds"] <= 0:
            raise ValueError("Invalid execution timeout")
        result = run_cell(request)
    except Exception as error:
        result = {"status": "error", "error_type": type(error).__name__,
                  "error": str(error)[:1500] if isinstance(error, (ValueError, SyntaxError, KeyError, NameError, sqlite3.Error))
                  else "Cell execution failed; check the selected tables, columns and operations."}
        if request.get("_simulated_actions"):
            result["simulated_actions"] = request["_simulated_actions"]
    print(json.dumps(result))


if __name__ == "__main__":
    main()
