"""
User Registration Module
Handles validation and registration logic for new applicants/users.
"""

import re
from typing import Tuple, Optional, Dict, Any
from config import MIN_PASSWORD_LENGTH
from src.database import insert_user, get_user_by_identifier
from src.authentication import hash_password

EMAIL_REGEX = re.compile(r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$")
PHONE_REGEX = re.compile(r"^\+?[0-9]{10,15}$")


def validate_registration_fields(
    full_name: str,
    username: str,
    email: str,
    phone: str,
    password: str,
    confirm_password: str
) -> Tuple[bool, str]:
    """
    Validate all registration inputs.
    Returns (is_valid, error_message).
    """
    # 1. Non-empty check
    if not full_name or not full_name.strip():
        return False, "Full Name is required."
    if len(full_name.strip()) < 2:
        return False, "Full Name must be at least 2 characters long."

    if not username or not username.strip():
        return False, "Username is required."
    if len(username.strip()) < 3:
        return False, "Username must be at least 3 characters long."
    if not re.match(r"^[a-zA-Z0-9_.-]+$", username.strip()):
        return False, "Username can only contain letters, numbers, underscores, dashes, or dots."

    if not email or not email.strip():
        return False, "Email address is required."
    if not EMAIL_REGEX.match(email.strip()):
        return False, "Please enter a valid email address (e.g. name@example.com)."

    if not phone or not phone.strip():
        return False, "Phone number is required."
    clean_phone = re.sub(r"[\s\-\(\)]", "", phone.strip())
    if not PHONE_REGEX.match(clean_phone):
        return False, "Please enter a valid phone number (10 to 15 digits)."

    if not password:
        return False, "Password is required."
    if len(password) < MIN_PASSWORD_LENGTH:
        return False, f"Password must be at least {MIN_PASSWORD_LENGTH} characters long."

    if password != confirm_password:
        return False, "Passwords do not match. Please re-enter your password."

    return True, ""


def register_user(
    full_name: str,
    username: str,
    email: str,
    phone: str,
    password: str,
    confirm_password: str
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """
    Validate inputs, check existing users, hash password, and persist to SQLite.
    Returns (success, message, user_dict).
    """
    is_valid, validation_error = validate_registration_fields(
        full_name=full_name,
        username=username,
        email=email,
        phone=phone,
        password=password,
        confirm_password=confirm_password
    )
    if not is_valid:
        return False, validation_error, None

    # Check for existing username or email before inserting
    existing_by_user = get_user_by_identifier(username.strip())
    if existing_by_user:
        return False, "Username already exists. Please choose another username.", None

    existing_by_email = get_user_by_identifier(email.strip())
    if existing_by_email:
        return False, "An account with this email address already exists.", None

    # Hash password
    pwd_hash = hash_password(password)

    # Insert into database
    clean_phone = re.sub(r"[\s\-\(\)]", "", phone.strip())
    success, msg, user_dict = insert_user(
        full_name=full_name.strip(),
        username=username.strip(),
        email=email.strip().lower(),
        phone=clean_phone,
        password_hash=pwd_hash
    )

    return success, msg, user_dict
