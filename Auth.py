"""
auth.py - simple, secure login gate for the Streamlit churn dashboard.

* Passwords are never stored in plain text: only salted PBKDF2-SHA256 hashes.
* Users live in .streamlit/secrets.toml (never committed to git).
* 5 failed attempts lock the login for the current browser session.

Create a password hash:
    python auth.py
"""
import getpass
import hashlib
import hmac
import secrets
import sys

ITERATIONS = 200_000
MAX_ATTEMPTS = 5


def hash_password(password: str, salt: str | None = None) -> str:
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), ITERATIONS)
    return f"pbkdf2${ITERATIONS}${salt}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, iters, salt, expected = stored.split("$")
        digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), int(iters))
        return hmac.compare_digest(digest.hex(), expected)
    except Exception:
        return False


def _load_users():
    import streamlit as st
    try:
        return {u: dict(v) for u, v in st.secrets["app_users"].items()}
    except Exception:
        return None


def require_login():
    """Call right after st.set_page_config(). Stops the app until the user is signed in."""
    import streamlit as st

    users = _load_users()
    if not users:
        st.error("Login is not configured. Copy `secrets.toml.example` to `.streamlit/secrets.toml` "
                 "and add at least one user (create a hash with `python auth.py`).")
        st.stop()

    if st.session_state.get("auth_user"):
        info = users.get(st.session_state["auth_user"], {})
        with st.sidebar:
            st.markdown(f"👤 **{info.get('name', st.session_state['auth_user'])}**  \n"
                        f"Role: {info.get('role', 'User')}")
            if st.button("Log out"):
                for k in ("auth_user", "auth_attempts"):
                    st.session_state.pop(k, None)
                st.rerun()
            st.divider()
        return

    attempts = st.session_state.get("auth_attempts", 0)
    _, mid, _ = st.columns([1, 1.2, 1])
    with mid:
        st.markdown("## 🔐 Sign in")
        st.caption("Customer Churn Prediction & Attrition Analysis")
        if attempts >= MAX_ATTEMPTS:
            st.error("Too many failed attempts. Refresh the page to try again.")
            st.stop()
        with st.form("login"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign in", type="primary")
        if submitted:
            record = users.get(username.strip())
            # verify against a dummy hash when the user is unknown (keeps timing similar)
            stored = record["password_hash"] if record else hash_password("x", "00" * 16)
            if verify_password(password, stored) and record:
                st.session_state["auth_user"] = username.strip()
                st.session_state["auth_attempts"] = 0
                st.rerun()
            st.session_state["auth_attempts"] = attempts + 1
            st.error(f"Invalid username or password. Attempts left: {MAX_ATTEMPTS - attempts - 1}")
    st.stop()


if __name__ == "__main__":
    pw = getpass.getpass("Enter a password to hash: ")
    if len(pw) < 8:
        sys.exit("Use at least 8 characters.")
    print("\nPaste this into .streamlit/secrets.toml as password_hash:\n")
    print(hash_password(pw))