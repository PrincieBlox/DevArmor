import os

def run_user_command(user_input: str):
    # Deliberate CWE-78 command injection to test DevArmor CI
    os.system(f"echo {user_input}")
