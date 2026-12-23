"""Command line interface of login-picture."""

import typer

from login_picture.capture import capture
from login_picture.encode import encode
from login_picture.recognize import recognize
from login_picture.stealthy import stealth

app = typer.Typer(no_args_is_help=True, help="Take a picture on login.")
app.command()(capture)
app.command()(recognize)
app.command()(encode)
app.command()(stealth)
