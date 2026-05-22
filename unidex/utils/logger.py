import sys


class Logger(object):
    def __init__(self, log_path, only_file=False):
        self.terminal = sys.stdout
        self.log_path = log_path
        self.only_file = only_file

    def write(self, message):
        if not self.only_file:
            self.terminal.write(message)
        with open(self.log_path, 'a') as f:
            f.write(message)

    def flush(self):
        pass
