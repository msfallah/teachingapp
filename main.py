import os
import subprocess
import sys


APP_MAP = {
    "1": "student_interface.py",
    "2": "lecturer_interface.py",
}


def resolve_default_app() -> str:
    """
    Prompt the user to select which Streamlit app to launch.

    Returns:
        str: The selected app filename.

    Raises:
        ValueError: If the user provides an invalid option.
    """
    prompt = (
        "Select application to launch:\n"
        "  1 - Student Interface\n"
        "  2 - Lecturer Interface\n"
        "Enter choice: "
    )
    user_input = input(prompt).strip()

    try:
        return APP_MAP[user_input]
    except KeyError:
        raise ValueError(f"Invalid selection: '{user_input}'. Expected one of {list(APP_MAP.keys())}.")


def run_streamlit_app(app_filename: str | None = None) -> None:
    """
    Launch the specified Streamlit application.

    Args:
        app_filename (str | None): The app file to run. If None, prompts the user.
    """
    app_filename = app_filename or resolve_default_app()

    if not os.path.isfile(app_filename):
        raise FileNotFoundError(f"Application file not found: {app_filename}")

    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", app_filename],
        check=True,
    )


if __name__ == "__main__":
    run_streamlit_app()