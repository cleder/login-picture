"""Command line interface of login-picture."""

import typer

from login_picture.align import align
from login_picture.encode import encode
from login_picture.recognize import recognize

app = typer.Typer(no_args_is_help=True, help="Take a picture on login.")
app.command()(recognize)
app.command()(encode)
app.command()(align)
