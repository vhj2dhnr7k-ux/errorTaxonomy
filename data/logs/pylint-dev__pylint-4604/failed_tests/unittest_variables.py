# Auto-extracted failed tests
import pytest

class TestVariablesChecker(CheckerTestCase):

    def test_bitbucket_issue_78(self):
        """Issue 78 report a false positive for unused-module"""
        module = astroid.parse("\n        from sys import path\n        path += ['stuff']\n        def func():\n            other = 1\n            return len(other)\n        ")
        with self.assertNoMessages():
            self.walk(module)

    @set_config(ignored_modules=('argparse',))
    def test_no_name_in_module_skipped(self):
        """Make sure that 'from ... import ...' does not emit a
        'no-name-in-module' with a module that is configured
        to be ignored.
        """
        node = astroid.extract_node('\n        from argparse import THIS_does_not_EXIST\n        ')
        with self.assertNoMessages():
            self.checker.visit_importfrom(node)

    def test_all_elements_without_parent(self):
        node = astroid.extract_node('__all__ = []')
        node.value.elts.append(astroid.Const('test'))
        root = node.root()
        with self.assertNoMessages():
            self.checker.visit_module(root)
            self.checker.leave_module(root)

    def test_redefined_builtin_ignored(self):
        node = astroid.parse('\n        from future.builtins import open\n        ')
        with self.assertNoMessages():
            self.checker.visit_module(node)

    @set_config(redefining_builtins_modules=('os',))
    def test_redefined_builtin_custom_modules(self):
        node = astroid.parse('\n        from os import open\n        ')
        with self.assertNoMessages():
            self.checker.visit_module(node)

    @set_config(redefining_builtins_modules=('os',))
    def test_redefined_builtin_modname_not_ignored(self):
        node = astroid.parse('\n        from future.builtins import open\n        ')
        with self.assertAddsMessages(Message('redefined-builtin', node=node.body[0], args='open')):
            self.checker.visit_module(node)

    @set_config(redefining_builtins_modules=('os',))
    def test_redefined_builtin_in_function(self):
        node = astroid.extract_node('\n        def test():\n            from os import open\n        ')
        with self.assertNoMessages():
            self.checker.visit_module(node.root())
            self.checker.visit_functiondef(node)

    def test_unassigned_global(self):
        node = astroid.extract_node('\n            def func():\n                global sys  #@\n                import sys, lala\n        ')
        msg = Message('global-statement', node=node, confidence=UNDEFINED)
        with self.assertAddsMessages(msg):
            self.checker.visit_global(node)

    def test_listcomp_in_decorator(self):
        """Make sure class attributes in scope for listcomp in decorator.

        https://github.com/PyCQA/pylint/issues/511
        """
        module = astroid.parse('\n        def dec(inp):\n            def inner(func):\n                print(inp)\n                return func\n            return inner\n\n\n        class Cls:\n\n            DATA = "foo"\n\n            @dec([x for x in DATA])\n            def fun(self):\n                pass\n        ')
        with self.assertNoMessages():
            self.walk(module)

    def test_listcomp_in_ancestors(self):
        """Ensure list comprehensions in base classes are scoped correctly

        https://github.com/PyCQA/pylint/issues/3434
        """
        module = astroid.parse('\n        import collections\n\n\n        l = ["a","b","c"]\n\n\n        class Foo(collections.namedtuple("Foo",[x+"_foo" for x in l])):\n            pass\n        ')
        with self.assertNoMessages():
            self.walk(module)

    def test_return_type_annotation(self):
        """Make sure class attributes in scope for return type annotations.

        https://github.com/PyCQA/pylint/issues/1976
        """
        module = astroid.parse('\n        class MyObject:\n            class MyType:\n                pass\n            def my_method(self) -> MyType:\n                pass\n        ')
        with self.assertNoMessages():
            self.walk(module)

class TestVariablesCheckerWithTearDown(CheckerTestCase):

    @set_config(callbacks=('callback_', '_callback'))
    def test_custom_callback_string(self):
        """Test the --calbacks option works."""
        node = astroid.extract_node("\n        def callback_one(abc):\n             ''' should not emit unused-argument. '''\n        ")
        with self.assertNoMessages():
            self.checker.visit_functiondef(node)
            self.checker.leave_functiondef(node)
        node = astroid.extract_node("\n        def two_callback(abc, defg):\n             ''' should not emit unused-argument. '''\n        ")
        with self.assertNoMessages():
            self.checker.visit_functiondef(node)
            self.checker.leave_functiondef(node)
        node = astroid.extract_node("\n        def normal_func(abc):\n             ''' should emit unused-argument. '''\n        ")
        with self.assertAddsMessages(Message('unused-argument', node=node['abc'], args='abc')):
            self.checker.visit_functiondef(node)
            self.checker.leave_functiondef(node)
        node = astroid.extract_node("\n        def cb_func(abc):\n             ''' Previous callbacks are overridden. '''\n        ")
        with self.assertAddsMessages(Message('unused-argument', node=node['abc'], args='abc')):
            self.checker.visit_functiondef(node)
            self.checker.leave_functiondef(node)

    @set_config(redefining_builtins_modules=('os',))
    def test_redefined_builtin_modname_not_ignored(self):
        node = astroid.parse('\n        from future.builtins import open\n        ')
        with self.assertAddsMessages(Message('redefined-builtin', node=node.body[0], args='open')):
            self.checker.visit_module(node)

    @set_config(redefining_builtins_modules=('os',))
    def test_redefined_builtin_in_function(self):
        node = astroid.extract_node('\n        def test():\n            from os import open\n        ')
        with self.assertNoMessages():
            self.checker.visit_module(node.root())
            self.checker.visit_functiondef(node)

    def test_import_as_underscore(self):
        node = astroid.parse('\n        import math as _\n        ')
        with self.assertNoMessages():
            self.walk(node)

    def test_lambda_in_classdef(self):
        node = astroid.parse('\n        class MyObject(object):\n            method1 = lambda func: func()\n            method2 = lambda function: function()\n        ')
        with self.assertNoMessages():
            self.walk(node)

    def test_nested_lambda(self):
        """Make sure variables from parent lambdas
        aren't noted as undefined

        https://github.com/PyCQA/pylint/issues/760
        """
        node = astroid.parse('\n        lambda x: lambda: x + 1\n        ')
        with self.assertNoMessages():
            self.walk(node)

    @set_config(ignored_argument_names=re.compile('arg'))
    def test_ignored_argument_names_no_message(self):
        """Make sure is_ignored_argument_names properly ignores
        function arguments"""
        node = astroid.parse('\n        def fooby(arg):\n            pass\n        ')
        with self.assertNoMessages():
            self.walk(node)

    @set_config(ignored_argument_names=re.compile('args|kwargs'))
    def test_ignored_argument_names_starred_args(self):
        node = astroid.parse('\n        def fooby(*args, **kwargs):\n            pass\n        ')
        with self.assertNoMessages():
            self.walk(node)

class TestMissingSubmodule(CheckerTestCase):

    @staticmethod
    def test_package_all():
        sys.path.insert(0, REGR_DATA_DIR)
        try:
            linter.check(os.path.join(REGR_DATA_DIR, 'package_all'))
            got = linter.reporter.finalize().strip()
            assert got == "E:  3: Undefined variable name 'missing' in __all__"
        finally:
            sys.path.pop(0)

