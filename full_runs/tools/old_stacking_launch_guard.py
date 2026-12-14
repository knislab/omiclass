"""Compatibility entrypoint after the approved CPU launch-hold release.

The owner released the native CPU hold on 13 December 2026 and retained the
original family-selecting stack. Keep the existing entrypoint imports working;
normal runner checks, configuration, receipts and scheduling apply unchanged.
This module never launches anything until its caller explicitly runs main.
"""


def guarded_main(main, task, lane, argv=None):
    import os
    import sys
    arguments=list(sys.argv[1:] if argv is None else argv)
    if os.environ.get('OMICLASS_CONFIG') or '--portable-config' in arguments:
        from omiclass_runtime.entrypoint import main as portable_main
        return portable_main(task,lane,arguments)
    return main(task, lane, argv)
