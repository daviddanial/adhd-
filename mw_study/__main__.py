"""
One entry point for everything (also used by the Windows .exe):

    python -m mw_study                     open the launcher window
    python -m mw_study study  [options]    run a session from the command line
    python -m mw_study train  [options]    train the classifier
    python -m mw_study export-model [options]   model -> JSON for the mobile app
"""
import sys


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    cmd = argv[0] if argv else ""
    if cmd == "study":
        from .study import main as run
        return run(argv[1:])
    if cmd == "train":
        from .train import main as run
        return run(argv[1:])
    if cmd == "export-model":
        from .export_model import main as run
        return run(argv[1:])
    if cmd in ("-h", "--help"):
        print(__doc__)
        return None
    from .launcher import main as run
    return run()


if __name__ == "__main__":
    main()
