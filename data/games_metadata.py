"""
Curated Steam game metadata. Real game names, genres, and approximate launch years.
We use this real metadata as the backbone, then layer synthetic player events on top.

Source: hand-curated from public Steam store listings. Prices and player base
estimates are approximate and used only for generating realistic synthetic patterns.
"""

GAMES = [
    # MMO / persistent worlds (high retention, slow churn)
    {"app_id": 1, "name": "Final Fantasy XIV", "genre": "MMO", "year": 2013, "price": 19.99, "retention_profile": "high"},
    {"app_id": 2, "name": "World of Warcraft", "genre": "MMO", "year": 2004, "price": 14.99, "retention_profile": "high"},
    {"app_id": 3, "name": "Lost Ark", "genre": "MMO", "year": 2022, "price": 0.00, "retention_profile": "high"},
    {"app_id": 4, "name": "Black Desert Online", "genre": "MMO", "year": 2016, "price": 9.99, "retention_profile": "high"},

    # Competitive multiplayer (medium-high retention, sticky)
    {"app_id": 5, "name": "Counter-Strike 2", "genre": "Competitive", "year": 2023, "price": 0.00, "retention_profile": "high"},
    {"app_id": 6, "name": "Dota 2", "genre": "Competitive", "year": 2013, "price": 0.00, "retention_profile": "high"},
    {"app_id": 7, "name": "Rainbow Six Siege", "genre": "Competitive", "year": 2015, "price": 19.99, "retention_profile": "medium"},
    {"app_id": 8, "name": "Apex Legends", "genre": "Competitive", "year": 2020, "price": 0.00, "retention_profile": "medium"},

    # AAA single-player (medium retention, finite content)
    {"app_id": 9, "name": "Cyberpunk 2077", "genre": "RPG", "year": 2020, "price": 59.99, "retention_profile": "medium"},
    {"app_id": 10, "name": "Elden Ring", "genre": "RPG", "year": 2022, "price": 59.99, "retention_profile": "medium"},
    {"app_id": 11, "name": "Baldur's Gate 3", "genre": "RPG", "year": 2023, "price": 59.99, "retention_profile": "medium"},
    {"app_id": 12, "name": "The Witcher 3", "genre": "RPG", "year": 2015, "price": 39.99, "retention_profile": "medium"},
    {"app_id": 13, "name": "Red Dead Redemption 2", "genre": "Action", "year": 2019, "price": 59.99, "retention_profile": "medium"},
    {"app_id": 14, "name": "Grand Theft Auto V", "genre": "Action", "year": 2015, "price": 29.99, "retention_profile": "high"},

    # Survival / sandbox (high retention via emergent gameplay)
    {"app_id": 15, "name": "Rust", "genre": "Survival", "year": 2018, "price": 39.99, "retention_profile": "high"},
    {"app_id": 16, "name": "Valheim", "genre": "Survival", "year": 2021, "price": 19.99, "retention_profile": "medium"},
    {"app_id": 17, "name": "Terraria", "genre": "Sandbox", "year": 2011, "price": 9.99, "retention_profile": "medium"},
    {"app_id": 18, "name": "Minecraft Dungeons", "genre": "Sandbox", "year": 2020, "price": 19.99, "retention_profile": "low"},

    # Indie hits (variable retention)
    {"app_id": 19, "name": "Hades", "genre": "Indie", "year": 2020, "price": 24.99, "retention_profile": "medium"},
    {"app_id": 20, "name": "Hollow Knight", "genre": "Indie", "year": 2017, "price": 14.99, "retention_profile": "low"},
    {"app_id": 21, "name": "Stardew Valley", "genre": "Indie", "year": 2016, "price": 14.99, "retention_profile": "medium"},
    {"app_id": 22, "name": "Vampire Survivors", "genre": "Indie", "year": 2022, "price": 4.99, "retention_profile": "low"},
    {"app_id": 23, "name": "Slay the Spire", "genre": "Indie", "year": 2019, "price": 24.99, "retention_profile": "medium"},

    # Co-op / party (medium retention, social)
    {"app_id": 24, "name": "Helldivers 2", "genre": "Co-op", "year": 2024, "price": 39.99, "retention_profile": "medium"},
    {"app_id": 25, "name": "Deep Rock Galactic", "genre": "Co-op", "year": 2020, "price": 29.99, "retention_profile": "medium"},
    {"app_id": 26, "name": "Phasmophobia", "genre": "Co-op", "year": 2020, "price": 13.99, "retention_profile": "low"},

    # Strategy (high retention, deep systems)
    {"app_id": 27, "name": "Civilization VI", "genre": "Strategy", "year": 2016, "price": 59.99, "retention_profile": "high"},
    {"app_id": 28, "name": "Total War: Warhammer III", "genre": "Strategy", "year": 2022, "price": 59.99, "retention_profile": "medium"},
    {"app_id": 29, "name": "Crusader Kings III", "genre": "Strategy", "year": 2020, "price": 49.99, "retention_profile": "high"},

    # Free-to-play casuals (low-medium retention)
    {"app_id": 30, "name": "Team Fortress 2", "genre": "Casual", "year": 2007, "price": 0.00, "retention_profile": "medium"},
]


def get_game(app_id: int) -> dict:
    """Lookup a game by app_id."""
    for game in GAMES:
        if game["app_id"] == app_id:
            return game
    raise ValueError(f"Unknown app_id: {app_id}")


def get_games_by_genre(genre: str) -> list:
    """Return all games of a given genre."""
    return [g for g in GAMES if g["genre"] == genre]


# Retention profile coefficients (used by the synthetic generator)
# These are the base daily activity probability on day 0 - they decay over time.
# Tuned so ~40-50% of players churn by day 14, matching typical game retention curves.
RETENTION_COEFFS = {
    "high": 0.82,
    "medium": 0.68,
    "low": 0.52,
}
