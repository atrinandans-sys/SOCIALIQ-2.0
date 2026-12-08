"""Official-API connectors.

These functions call the platforms' OFFICIAL APIs and only run when you supply
your own credentials through environment variables (see README.md). No simulated
or fake social media data is ever generated here.
"""
import os

import requests

from utils.helpers import CredentialError, SocialIQError, get_logger

logger = get_logger("api")
TIMEOUT_SECONDS = 15
GRAPH_BASE = "https://graph.facebook.com/v19.0"
YOUTUBE_BASE = "https://www.googleapis.com/youtube/v3"

CREDENTIAL_KEYS = {
    "YouTube": ["YOUTUBE_API_KEY", "YOUTUBE_CHANNEL_ID"],
    "Instagram": ["INSTAGRAM_ACCESS_TOKEN", "INSTAGRAM_BUSINESS_ID"],
    "Facebook": ["FACEBOOK_PAGE_TOKEN", "FACEBOOK_PAGE_ID"],
}


def credential_status():
    """Return {platform: True/False} indicating whether credentials are present."""
    return {platform: all(os.getenv(key) for key in keys) for platform, keys in CREDENTIAL_KEYS.items()}


def _get(url, params):
    try:
        response = requests.get(url, params=params, timeout=TIMEOUT_SECONDS)
    except requests.RequestException as exc:
        logger.exception("Network error calling %s", url)
        raise SocialIQError(f"Network error while contacting the official API: {exc}") from exc
    if response.status_code != 200:
        try:
            message = response.json().get("error", {}).get("message", response.text)
        except ValueError:
            message = response.text
        raise SocialIQError(f"Official API returned HTTP {response.status_code}: {message}")
    return response.json()


def fetch_youtube_channel_stats():
    """Channel-level statistics from the YouTube Data API v3 (requires an API key)."""
    key, channel_id = os.getenv("YOUTUBE_API_KEY"), os.getenv("YOUTUBE_CHANNEL_ID")
    if not key or not channel_id:
        raise CredentialError("YouTube credentials missing: set YOUTUBE_API_KEY and YOUTUBE_CHANNEL_ID.")
    data = _get(f"{YOUTUBE_BASE}/channels", {"part": "statistics,snippet", "id": channel_id, "key": key})
    items = data.get("items", [])
    if not items:
        raise SocialIQError("No YouTube channel matches the configured YOUTUBE_CHANNEL_ID.")
    stats = items[0].get("statistics", {})
    return {
        "platform": "YouTube",
        "account": items[0].get("snippet", {}).get("title", ""),
        "followers": int(stats.get("subscriberCount", 0)),
        "total_posts": int(stats.get("videoCount", 0)),
        "total_views": int(stats.get("viewCount", 0)),
        "source": "YouTube Data API v3",
    }


def fetch_instagram_account_stats():
    """Account-level statistics from the Instagram Graph API (business/creator account)."""
    token, user_id = os.getenv("INSTAGRAM_ACCESS_TOKEN"), os.getenv("INSTAGRAM_BUSINESS_ID")
    if not token or not user_id:
        raise CredentialError("Instagram credentials missing: set INSTAGRAM_ACCESS_TOKEN and INSTAGRAM_BUSINESS_ID.")
    data = _get(f"{GRAPH_BASE}/{user_id}", {"fields": "username,followers_count,media_count", "access_token": token})
    return {
        "platform": "Instagram",
        "account": data.get("username", ""),
        "followers": int(data.get("followers_count", 0)),
        "total_posts": int(data.get("media_count", 0)),
        "total_views": None,
        "source": "Instagram Graph API",
    }


def fetch_facebook_page_stats():
    """Page-level statistics from the Facebook Graph API (requires a Page access token)."""
    token, page_id = os.getenv("FACEBOOK_PAGE_TOKEN"), os.getenv("FACEBOOK_PAGE_ID")
    if not token or not page_id:
        raise CredentialError("Facebook credentials missing: set FACEBOOK_PAGE_TOKEN and FACEBOOK_PAGE_ID.")
    data = _get(f"{GRAPH_BASE}/{page_id}", {"fields": "name,followers_count,fan_count", "access_token": token})
    return {
        "platform": "Facebook",
        "account": data.get("name", ""),
        "followers": int(data.get("followers_count", data.get("fan_count", 0))),
        "total_posts": None,
        "total_views": None,
        "source": "Facebook Graph API",
    }


_FETCHERS = {
    "YouTube": fetch_youtube_channel_stats,
    "Instagram": fetch_instagram_account_stats,
    "Facebook": fetch_facebook_page_stats,
}


def fetch_account_stats(platform):
    """Dispatch to the official connector for a platform."""
    if platform not in _FETCHERS:
        raise SocialIQError(f"No official connector for platform '{platform}'.")
    return _FETCHERS[platform]()
