"""
Authentication & Session Management Module
Provides cryptographic password hashing, user verification, and active session handling.
"""

import hashlib
from typing import Optional, Dict, Any, Tuple
from config import PASSWORD_SALT
from src.database import get_user_by_identifier


class SessionManager:
    """Singleton session state manager holding active user context."""
    _current_user: Optional[Dict[str, Any]] = None

    @classmethod
    def set_user(cls, user_data: Dict[str, Any]) -> None:
        """Store active logged-in user session."""
        cls._current_user = {
            "user_id": user_data["user_id"],
            "full_name": user_data["full_name"],
            "username": user_data["username"],
            "email": user_data["email"],
            "phone": user_data.get("phone", ""),
            "registration_date": user_data.get("registration_date", "")
        }

    @classmethod
    def get_user(cls) -> Optional[Dict[str, Any]]:
        """Retrieve current session dictionary."""
        return cls._current_user

    @classmethod
    def clear_session(cls) -> None:
        """Destroy active user session."""
        cls._current_user = None

    @classmethod
    def is_logged_in(cls) -> bool:
        """Check if a session is currently active."""
        return cls._current_user is not None


def hash_password(password: str, salt: str = PASSWORD_SALT) -> str:
    """
    Hash a plain text password using salted SHA-256.
    """
    combined = f"{salt}:{password}".encode("utf-8")
    return hashlib.sha256(combined).hexdigest()


def verify_password(plain_password: str, stored_hash: str, salt: str = PASSWORD_SALT) -> bool:
    """
    Verify plain text password against stored hash.
    """
    computed_hash = hash_password(plain_password, salt=salt)
    return computed_hash == stored_hash


def authenticate_user(identifier: str, password: str) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """
    Authenticate user by username or email and plain password.
    Sets active session on success.
    Returns (success, message, user_dict).
    """
    if not identifier or not identifier.strip():
        return False, "Please enter your username or email.", None
    if not password:
        return False, "Please enter your password.", None

    user = get_user_by_identifier(identifier.strip())
    if not user:
        return False, "Account not found with provided username/email.", None

    stored_hash = user.get("password_hash", "")
    if not verify_password(password, stored_hash):
        return False, "Incorrect password. Please try again.", None

    SessionManager.set_user(user)
    return True, f"Welcome back, {user['full_name']}!", SessionManager.get_user()


def logout_user() -> None:
    """Log out active user and reset session."""
    SessionManager.clear_session()
