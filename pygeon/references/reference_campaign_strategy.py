"""Strategies how to priortize and select geo data when multiple sources/options available."""

from abc import ABC, abstractmethod
from datetime import datetime, timedelta, date
from typing import List, Tuple, Optional, Dict

from pygeon.enums import CampaignDate, State, RankingOrder, RankingDimension
from pygeon.types import ReferenceTile, DSM


def select_dsm_tile(available: List[DSM], preferred_state: State) -> DSM:
    """If multiple DSMs are available for one tile, select the one from preferred state."""

    if not available:
        raise ValueError("No laz files passed for selection")

    selected: DSM = available[0]

    for a in available:
        if a.state == preferred_state:
            return a

    return selected


class ReferenceCampaignStrategy(ABC):
    @abstractmethod
    def select_reference_campaign(
        self,
        campaign_date: CampaignDate,
        preferred_state: State,
        available_reference_campaigns: List[ReferenceTile],
        availability_all_local_tiles: Optional[Dict[Tuple[int, int], List[ReferenceTile]]] = None,
    ) -> List[ReferenceTile]:
        raise NotImplementedError


class ClosestReferenceCampaign(ReferenceCampaignStrategy):
    """Get orthophotos only for closest reference

    'closest' can be related year, season and preferred state.
    """

    ranking_order: Tuple[RankingDimension, ...] = RankingOrder.YEAR_STATE_SEASON.value

    def __init__(self, ranking_order: RankingOrder = RankingOrder.YEAR_STATE_SEASON) -> None:
        super().__init__()
        self.ranking_order: Tuple[RankingDimension, ...] = ranking_order.value

    @staticmethod
    def _parse_campaign_date(campaign_date: CampaignDate) -> datetime:
        return datetime.strptime(campaign_date.value, "%Y-%m-%d-%H-%M-%S")

    @staticmethod
    def _month_to_season_index(month: int) -> int:

        if month in (12, 1, 2):
            return 0  # winter
        elif month in (3, 4, 5):
            return 1  # spring
        elif month in (6, 7, 8):
            return 2  # summer
        elif month in (9, 10, 11):
            return 3  # autumn

        raise ValueError(f"Unknown month index: {month}")

    @staticmethod
    def _cyclic_season_distance(a: int, b: int) -> int:
        diff = abs(a - b) % 4
        return min(diff, 4 - diff)

    def compute_temporal_score(self, campaign_date: CampaignDate, ref_tile: ReferenceTile) -> Tuple[int, int]:

        dt = self._parse_campaign_date(campaign_date)
        season_idx = self._month_to_season_index(dt.month)
        ref_season_idx = self._month_to_season_index(ref_tile.recording_date.month)

        season_score = self._cyclic_season_distance(season_idx, ref_season_idx)
        year_score = abs(dt.year - ref_tile.recording_date.year)

        return season_score, year_score

    def _compute_state_penalty(self, preferred_state: State, ref_tile: ReferenceTile) -> int:
        return 0 if ref_tile.state == preferred_state else 1

    def _sort_key(
        self, campaign_date: CampaignDate, preferred_state: State, ref_tile: ReferenceTile
    ) -> Tuple[int, ...]:

        season_score, year_score = self.compute_temporal_score(campaign_date, ref_tile)
        state_penalty = self._compute_state_penalty(preferred_state, ref_tile)

        dim_to_value = {
            RankingDimension.YEAR: year_score,
            RankingDimension.SEASON: season_score,
            RankingDimension.STATE: state_penalty,
        }

        return tuple(dim_to_value[dim] for dim in self.ranking_order)

    def select_reference_campaign(
        self,
        campaign_date: CampaignDate,
        preferred_state: State,
        available_reference_campaigns: List[ReferenceTile],
        availability_all_local_tiles: Optional[Dict[Tuple[int, int], List[ReferenceTile]]] = None,
    ) -> List[ReferenceTile]:

        reference_campaign = min(
            available_reference_campaigns,
            key=lambda rc: self._sort_key(campaign_date, preferred_state, rc),
        )

        return [reference_campaign]


class AllPossibleYearCampaigns(ReferenceCampaignStrategy):
    """Get references for all years that are available for a footprint.

    This included orthophotos from different years, seasons, and states (NRW, RLP).
    This can optionally be narrowed down to N 'closest' elements.
    """

    TileKey = Tuple[int, int]
    Availability = Dict[TileKey, List[ReferenceTile]]
    Selection = Dict[TileKey, ReferenceTile]

    def __init__(self, tolerance_months: int = 3, prefer_state_penalty_days: int = 7, closest_n_years: int = -1):

        self.cached_tile_results: Dict[Tuple, Dict[int, AllPossibleYearCampaigns.Selection]] = {}

        self.closest_n_years = closest_n_years
        self.tolerance_months = tolerance_months
        self.prefer_state_penalty_days = prefer_state_penalty_days

    @staticmethod
    def _tolerance_delta(tolerance_months: int) -> timedelta:
        # get timedelta from tolerance in months (only approx.)
        return timedelta(days=30 * tolerance_months)

    @staticmethod
    def _year_window(year: int, tolerance_months: int) -> Tuple[date, date]:
        # get date window for year (e.g. 2022) with optional additional tolerance in months
        # i.e. if tolerance is 3 months then window is from Oct. 21 until Mar. 23
        lo = date(year, 1, 1) - AllPossibleYearCampaigns._tolerance_delta(tolerance_months)
        hi = date(year, 12, 31) + AllPossibleYearCampaigns._tolerance_delta(tolerance_months)
        return lo, hi

    @staticmethod
    def _distance_to_year_days(d: date, year: int) -> int:
        # get distance of a given date to a year (0101 -> 3112) in days
        # if the date is within the given year, distance is zero
        start = date(year, 1, 1)
        end = date(year, 12, 31)
        if start <= d <= end:
            return 0
        if d < start:
            return (start - d).days
        return (d - end).days

    @staticmethod
    def _pick_for_year(
        candidates: List[ReferenceTile],
        year: int,
        preferred_state: State,
        tolerance_months: int,
        prefer_state_penalty_days: int,
    ) -> Optional[ReferenceTile]:

        # for a given tile (and its possible, available versions), pick the best one for a given year
        # if there is no suiting tile available for the target year, returns None

        if not candidates:
            return None

        lo, hi = AllPossibleYearCampaigns._year_window(year, tolerance_months)
        pool = [c for c in candidates if lo <= c.recording_date <= hi]

        if not pool:
            return None

        def score(c: ReferenceTile) -> Tuple[int, int, int, str]:

            time_cost = AllPossibleYearCampaigns._distance_to_year_days(c.recording_date, year)
            state_cost = 0 if c.state == preferred_state else prefer_state_penalty_days

            # deterministic tie-breakers
            pref_rank = 0 if c.state == preferred_state else 1
            return (time_cost + state_cost, time_cost, pref_rank, c.url)

        return min(pool, key=score)

    @staticmethod
    def build_best_effort_selections_auto_years(
        availability_all_local_tiles: Availability,
        preferred_state: State,
        tolerance_months: int,
        prefer_state_penalty_days: int = 7,
    ) -> Dict[int, Selection]:

        # derive candidate years automatically
        years = sorted({rt.recording_date.year for tiles in availability_all_local_tiles.values() for rt in tiles})

        results: Dict[int, AllPossibleYearCampaigns.Selection] = {}
        seen_signatures: set[Tuple[Tuple[AllPossibleYearCampaigns.TileKey, Tuple[str, str, int]], ...]] = set()

        for y in years:
            selection: AllPossibleYearCampaigns.Selection = {}
            complete = True

            for tile_key, candidates in availability_all_local_tiles.items():
                best = AllPossibleYearCampaigns._pick_for_year(
                    candidates=candidates,
                    year=y,
                    preferred_state=preferred_state,
                    tolerance_months=tolerance_months,
                    prefer_state_penalty_days=prefer_state_penalty_days,
                )

                if best is None:
                    complete = False
                    break

                selection[tile_key] = best

            if not complete:
                continue

            # dedup by chosen per-tile version signature
            signature = tuple(
                (k, (str(v.state), v.recording_date.isoformat(), hash(v.url)))
                for k, v in sorted(selection.items(), key=lambda kv: kv[0])
            )

            if signature in seen_signatures:
                continue

            seen_signatures.add(signature)
            results[y] = selection

        return results

    @staticmethod
    def nearest_years(years: list[int], target: int, n: int) -> list[int]:
        return sorted(years, key=lambda y: abs(y - target))[:n]

    def select_reference_campaign(
        self,
        campaign_date: CampaignDate,
        preferred_state: State,
        available_reference_campaigns: List[ReferenceTile],
        availability_all_local_tiles: Optional[Dict[Tuple[int, int], List[ReferenceTile]]] = None,
    ) -> List[ReferenceTile]:

        if availability_all_local_tiles is None:
            raise ValueError("To compute best year combinations, all available local tiles must be given")

        # 'availability_all_local_tiles' is a dict containing for all current tiles (xy)
        #   the list of all reference tiles (different dates)
        # 'key' is the identifier for this current setup (i.e. combination of local xy tiles)
        key = tuple(sorted(availability_all_local_tiles.keys()))

        if key not in self.cached_tile_results:
            result = AllPossibleYearCampaigns.build_best_effort_selections_auto_years(
                availability_all_local_tiles=availability_all_local_tiles,
                preferred_state=preferred_state,
                tolerance_months=self.tolerance_months,
                prefer_state_penalty_days=self.prefer_state_penalty_days,
            )

            self.cached_tile_results[key] = result

        # get the selection by year, i.e., keys are years and the values are dicts for each xy tile
        selection_by_years = self.cached_tile_results[key]
        years = sorted(selection_by_years.keys())

        _xys = [(a.x, a.y) for a in available_reference_campaigns]
        assert len(set(_xys)) == 1, "All tiles in 'available_reference_campaigns' should be from the same tile (xy)"

        campaign_year = int(campaign_date.value[:4])

        if self.closest_n_years > 0:
            years = AllPossibleYearCampaigns.nearest_years(years=years, target=campaign_year, n=self.closest_n_years)

        # get key (xy) for actual requested tile
        tile_key = (available_reference_campaigns[0].x, available_reference_campaigns[0].y)
        # get a list of references by year
        ref_tiles = [selection_by_years[y][tile_key] for y in years]

        return ref_tiles


class CurrentFeedOnly(ReferenceCampaignStrategy):
    """Select only tiles coming from current feeds (exclude historic sources)."""

    @staticmethod
    def _is_historic_url(url: str) -> bool:
        lowered = url.lower()
        return "geo4.service24.rlp.de" in lowered or "/hist/" in lowered or "hist_dop" in lowered

    def select_reference_campaign(
        self,
        campaign_date: CampaignDate,
        preferred_state: State,
        available_reference_campaigns: List[ReferenceTile],
        availability_all_local_tiles: Optional[Dict[Tuple[int, int], List[ReferenceTile]]] = None,
    ) -> List[ReferenceTile]:
        current = [ref for ref in available_reference_campaigns if not self._is_historic_url(ref.url)]
        if not current:
            raise ValueError("No current-feed reference tiles available for selection")
        selected = max(current, key=lambda ref: ref.recording_date)
        return [selected]
