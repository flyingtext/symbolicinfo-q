import errno, fcntl, os, pty, select, struct, subprocess, sys, termios, time
exe=sys.argv[1]
def session(interrupt=False):
    master, slave=pty.openpty()
    before=termios.tcgetattr(slave)
    fcntl.ioctl(slave,termios.TIOCSWINSZ,struct.pack('HHHH',36,110,0,0))
    p=subprocess.Popen([exe],stdin=slave,stdout=slave,stderr=slave,close_fds=True)
    data=bytearray()
    def collect(seconds):
        end=time.monotonic()+seconds
        while time.monotonic()<end:
            if select.select([master],[],[],max(0,end-time.monotonic()))[0]:
                try: data.extend(os.read(master,65536))
                except OSError as e:
                    if e.errno!=errno.EIO:raise
                    break
    try:
        collect(.3)
        assert b'\x1b[?1049h' in data and b'Carrier Sudoku' in data, data
        if interrupt:
            os.write(master,b'\x03')
        else:
            os.write(master,b'2 h')  # candidate pin, freeze, help
            collect(.2)
            assert b'DISPLAY FROZEN' in data and b'Only the display freezes' in data, data
            fcntl.ioctl(slave,termios.TIOCSWINSZ,struct.pack('HHHH',20,72,0,0))
            os.write(master,b'r\t\x1b[B\x1b[C+-')
            collect(.2)
            os.write(master,b'q')
        collect(3)
        assert p.wait(timeout=5)==(130 if interrupt else 0)
        assert b'\x1b[?1049l' in data and b'\x1b[?25h' in data
        if not interrupt:assert b'display_probe_completed=500' in data, 'q stopped computation'
        assert termios.tcgetattr(slave)==before, 'terminal attributes not restored'
    finally:
        if p.poll() is None:p.kill();p.wait()
        os.close(master);os.close(slave)
session();session(True)
print('Sudoku PTY dashboard: candidate selection, freeze, resume, pan, resize, close, interrupt and terminal restoration passed')
