import signal

from .server import main


def _hangup(*_):
    raise SystemExit(0)


# A closed SSH terminal sends SIGHUP, whose default action kills the process with no clean-up:
# the motor controller would keep repeating the last command. Exit through main()'s shutdown
# (which stops the motors) instead. Left alone when ignored on purpose (nohup).
if hasattr(signal, "SIGHUP") and signal.getsignal(signal.SIGHUP) == signal.SIG_DFL:
    signal.signal(signal.SIGHUP, _hangup)

main()
