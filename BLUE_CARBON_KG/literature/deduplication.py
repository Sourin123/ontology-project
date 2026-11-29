"""Publication deduplication: exact normalized DOI matching and fuzzy title matching."""
import logging
import re
import string
import unicodedata
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

from sqlalchemy.orm import Session

from config.database import Publication

logger = logging.getLogger(__name__)

JACCARD_THRESHOLD = 0.85


def normalize_doi(doi: Optional[str]) -> Optional[str]:
    """Normalize a DOI to its bare lowercase form."""
    if not doi:
        return None
    doi = doi.strip().lower()
    for prefix in (
        "https://doi.org/",
        "http://doi.org/",
        "https://dx.doi.org/",
        "http://dx.doi.org/",
        "doi:",
    ):
        if doi.startswith(prefix):
            doi = doi[len(prefix):]
            break
    return doi.strip().rstrip("/") or None


def normalize_title(title: Optional[str]) -> str:
    """Normalize a publication title (Unicode NFKD, lowercase, strip punctuation, collapse spaces)."""
    if not title:
        return ""
    title = unicodedata.normalize("NFKD", title)
    title = "".join(ch for ch in title if not unicodedata.combining(ch))
    title = title.lower()
    title = title.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", title).strip()


def jaccard_similarity(set_a: Set[str], set_b: Set[str]) -> float:
    """Compute Jaccard similarity in [0, 1] between two token sets."""
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def title_similarity(title1: Optional[str], title2: Optional[str]) -> float:
    """Compute Jaccard token similarity between two publication titles."""
    t1 = set(normalize_title(title1).split())
    t2 = set(normalize_title(title2).split())
    if not t1 or not t2:
        return 0.0
    return jaccard_similarity(t1, t2)


def deduplicate_publications(
    session: Session,
    similarity_threshold: float = JACCARD_THRESHOLD,
    dry_run: bool = False,
) -> Dict[str, int]:
    """Identify and mark duplicate publications using DOI normalization and title similarity.

    Sets ``is_duplicate = True`` and ``duplicate_of_id = canonical.id`` on duplicate rows.
    Returns ``{"doi_duplicates": N, "title_duplicates": N, "duplicates_removed": N}``.
    """
    stats = {"doi_duplicates": 0, "title_duplicates": 0, "duplicates_removed": 0}

    all_pubs: List[Publication] = (
        session.query(Publication)
        .filter(Publication.is_duplicate == False)
        .order_by(Publication.id)
        .all()
    )

    doi_groups: Dict[str, List[Publication]] = defaultdict(list)
    no_doi_pubs: List[Publication] = []

    for pub in all_pubs:
        ndoi = normalize_doi(pub.doi)
        if ndoi:
            doi_groups[ndoi].append(pub)
        else:
            no_doi_pubs.append(pub)

    # Phase 1: Normalized DOI-exact matching
    canonical_pubs: List[Publication] = []
    for ndoi, group in doi_groups.items():
        canonical = group[0]
        canonical_pubs.append(canonical)
        for dup in group[1:]:
            stats["doi_duplicates"] += 1
            stats["duplicates_removed"] += 1
            if not dry_run:
                dup.is_duplicate = True
                dup.duplicate_of_id = canonical.id

    # Phase 2: Fuzzy title matching across all non-duplicate titles
    ref_tokens: List[Tuple[Publication, Set[str]]] = []
    for pub in canonical_pubs:
        nt = normalize_title(pub.title)
        if nt:
            ref_tokens.append((pub, set(nt.split())))

    for pub in no_doi_pubs:
        nt = normalize_title(pub.title)
        if not nt:
            continue
        tokens = set(nt.split())
        if len(tokens) < 3:
            continue

        matched_canonical: Optional[Publication] = None
        for ref_pub, ref_tok in ref_tokens:
            if ref_pub.id == pub.id:
                continue
            if jaccard_similarity(tokens, ref_tok) >= similarity_threshold:
                matched_canonical = ref_pub
                break

        if matched_canonical is not None:
            stats["title_duplicates"] += 1
            stats["duplicates_removed"] += 1
            if not dry_run:
                pub.is_duplicate = True
                pub.duplicate_of_id = matched_canonical.id
        else:
            ref_tokens.append((pub, tokens))

    if not dry_run:
        session.flush()

    logger.info(
        "Deduplication complete: DOI=%d, title=%d, total marked=%d",
        stats["doi_duplicates"],
        stats["title_duplicates"],
        stats["duplicates_removed"],
    )
    return stats
