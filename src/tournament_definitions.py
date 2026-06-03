from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class TournamentDefinition:
    year: int
    cutoff: str
    groups: Dict[str, list[str]]
    champion: str
    finalists: Tuple[str, str]
    semifinalists: Tuple[str, str, str, str]
    r16_teams: Tuple[str, ...]
    qf_teams: Tuple[str, ...]


TOURNAMENTS_32: Dict[int, TournamentDefinition] = {
    2014: TournamentDefinition(
        year=2014,
        cutoff="2014-06-01",
        groups={
            "A": ["Brazil", "Croatia", "Mexico", "Cameroon"],
            "B": ["Spain", "Netherlands", "Chile", "Australia"],
            "C": ["Colombia", "Greece", "Ivory Coast", "Japan"],
            "D": ["Uruguay", "Costa Rica", "England", "Italy"],
            "E": ["Switzerland", "Ecuador", "France", "Honduras"],
            "F": ["Argentina", "Bosnia and Herzegovina", "Iran", "Nigeria"],
            "G": ["Germany", "Portugal", "Ghana", "United States"],
            "H": ["Belgium", "Algeria", "Russia", "South Korea"],
        },
        champion="Germany",
        finalists=("Germany", "Argentina"),
        semifinalists=("Germany", "Argentina", "Brazil", "Netherlands"),
        r16_teams=("Brazil", "Mexico", "Netherlands", "Chile", "Colombia", "Greece", "Costa Rica", "Uruguay", "France", "Switzerland", "Argentina", "Nigeria", "Germany", "Algeria", "Belgium", "United States"),
        qf_teams=("Brazil", "Colombia", "France", "Germany", "Netherlands", "Costa Rica", "Argentina", "Belgium"),
    ),
    2018: TournamentDefinition(
        year=2018,
        cutoff="2018-06-01",
        groups={
            "A": ["Russia", "Saudi Arabia", "Egypt", "Uruguay"],
            "B": ["Portugal", "Spain", "Morocco", "Iran"],
            "C": ["France", "Australia", "Peru", "Denmark"],
            "D": ["Argentina", "Iceland", "Croatia", "Nigeria"],
            "E": ["Brazil", "Switzerland", "Costa Rica", "Serbia"],
            "F": ["Germany", "Mexico", "Sweden", "South Korea"],
            "G": ["Belgium", "Panama", "Tunisia", "England"],
            "H": ["Poland", "Senegal", "Colombia", "Japan"],
        },
        champion="France",
        finalists=("France", "Croatia"),
        semifinalists=("France", "Croatia", "Belgium", "England"),
        r16_teams=("Uruguay", "Russia", "Spain", "Portugal", "France", "Argentina", "Croatia", "Denmark", "Brazil", "Mexico", "Belgium", "Japan", "Sweden", "Switzerland", "Colombia", "England"),
        qf_teams=("Uruguay", "France", "Brazil", "Belgium", "Russia", "Croatia", "Sweden", "England"),
    ),
    2022: TournamentDefinition(
        year=2022,
        cutoff="2022-11-01",
        groups={
            "A": ["Qatar", "Ecuador", "Senegal", "Netherlands"],
            "B": ["England", "Iran", "United States", "Wales"],
            "C": ["Argentina", "Saudi Arabia", "Mexico", "Poland"],
            "D": ["France", "Australia", "Denmark", "Tunisia"],
            "E": ["Spain", "Costa Rica", "Germany", "Japan"],
            "F": ["Belgium", "Canada", "Morocco", "Croatia"],
            "G": ["Brazil", "Serbia", "Switzerland", "Cameroon"],
            "H": ["Portugal", "Ghana", "Uruguay", "South Korea"],
        },
        champion="Argentina",
        finalists=("Argentina", "France"),
        semifinalists=("Argentina", "France", "Croatia", "Morocco"),
        r16_teams=("Netherlands", "Senegal", "England", "United States", "Argentina", "Poland", "France", "Australia", "Japan", "Spain", "Morocco", "Croatia", "Brazil", "South Korea", "Portugal", "Switzerland"),
        qf_teams=("Netherlands", "Argentina", "Croatia", "Brazil", "England", "France", "Morocco", "Portugal"),
    ),
}
