from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class TournamentDefinitionV3:
    year: int
    cutoff: str
    hosts: Tuple[str, ...]
    groups: Dict[str, list[str]]
    champion: str
    finalists: Tuple[str, str]
    semifinalists: Tuple[str, str, str, str]
    r16_teams: Tuple[str, ...]
    qf_teams: Tuple[str, ...]


WORLD_CUPS_32_V3: Dict[int, TournamentDefinitionV3] = {
    2002: TournamentDefinitionV3(
        year=2002,
        cutoff="2002-05-20",
        hosts=("Japan", "South Korea"),
        groups={
            "A": ["France", "Senegal", "Uruguay", "Denmark"],
            "B": ["Spain", "Slovenia", "Paraguay", "South Africa"],
            "C": ["Brazil", "Turkey", "China", "Costa Rica"],
            "D": ["South Korea", "Poland", "United States", "Portugal"],
            "E": ["Germany", "Saudi Arabia", "Republic of Ireland", "Cameroon"],
            "F": ["Argentina", "Nigeria", "England", "Sweden"],
            "G": ["Italy", "Ecuador", "Croatia", "Mexico"],
            "H": ["Japan", "Belgium", "Russia", "Tunisia"],
        },
        champion="Brazil",
        finalists=("Brazil", "Germany"),
        semifinalists=("Brazil", "Germany", "South Korea", "Turkey"),
        r16_teams=("Denmark", "Senegal", "Spain", "Paraguay", "Brazil", "Turkey", "South Korea", "United States", "Germany", "Republic of Ireland", "Sweden", "England", "Mexico", "Italy", "Japan", "Belgium"),
        qf_teams=("Germany", "United States", "England", "Brazil", "Spain", "South Korea", "Senegal", "Turkey"),
    ),
    2006: TournamentDefinitionV3(
        year=2006,
        cutoff="2006-06-01",
        hosts=("Germany",),
        groups={
            "A": ["Germany", "Costa Rica", "Poland", "Ecuador"],
            "B": ["England", "Paraguay", "Trinidad and Tobago", "Sweden"],
            "C": ["Argentina", "Ivory Coast", "Serbia and Montenegro", "Netherlands"],
            "D": ["Mexico", "Iran", "Angola", "Portugal"],
            "E": ["Italy", "Ghana", "United States", "Czechia"],
            "F": ["Brazil", "Croatia", "Australia", "Japan"],
            "G": ["France", "Switzerland", "South Korea", "Togo"],
            "H": ["Spain", "Ukraine", "Tunisia", "Saudi Arabia"],
        },
        champion="Italy",
        finalists=("Italy", "France"),
        semifinalists=("Italy", "France", "Germany", "Portugal"),
        r16_teams=("Germany", "Ecuador", "England", "Sweden", "Argentina", "Netherlands", "Portugal", "Mexico", "Italy", "Ghana", "Brazil", "Australia", "Switzerland", "France", "Spain", "Ukraine"),
        qf_teams=("Germany", "Argentina", "Italy", "Ukraine", "England", "Portugal", "Brazil", "France"),
    ),
    2010: TournamentDefinitionV3(
        year=2010,
        cutoff="2010-06-01",
        hosts=("South Africa",),
        groups={
            "A": ["South Africa", "Mexico", "Uruguay", "France"],
            "B": ["Argentina", "Nigeria", "South Korea", "Greece"],
            "C": ["England", "United States", "Algeria", "Slovenia"],
            "D": ["Germany", "Australia", "Serbia", "Ghana"],
            "E": ["Netherlands", "Denmark", "Japan", "Cameroon"],
            "F": ["Italy", "Paraguay", "New Zealand", "Slovakia"],
            "G": ["Brazil", "North Korea", "Ivory Coast", "Portugal"],
            "H": ["Spain", "Switzerland", "Honduras", "Chile"],
        },
        champion="Spain",
        finalists=("Spain", "Netherlands"),
        semifinalists=("Spain", "Netherlands", "Germany", "Uruguay"),
        r16_teams=("Uruguay", "Mexico", "Argentina", "South Korea", "United States", "England", "Germany", "Ghana", "Netherlands", "Japan", "Paraguay", "Slovakia", "Brazil", "Portugal", "Spain", "Chile"),
        qf_teams=("Uruguay", "Ghana", "Netherlands", "Brazil", "Argentina", "Germany", "Paraguay", "Spain"),
    ),
    2014: TournamentDefinitionV3(
        year=2014,
        cutoff="2014-06-01",
        hosts=("Brazil",),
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
    2018: TournamentDefinitionV3(
        year=2018,
        cutoff="2018-06-01",
        hosts=("Russia",),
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
    2022: TournamentDefinitionV3(
        year=2022,
        cutoff="2022-11-01",
        hosts=("Qatar",),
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
