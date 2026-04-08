#!/usr/bin/env python3
"""
Embedding-Based Tag Deduplicator.

Scans all images in a directory, collects every unique XMP Subject tag,
computes text embeddings for semantic similarity, clusters similar tags
via DBSCAN, and rewrites the metadata so that each cluster uses a single
representative tag.

Requires:
    - A running embedding model server (OpenAI-compatible ``/v1/embeddings``)
    - ``exiftool`` on PATH
    - Python packages: requests, numpy, scikit-learn
"""

import argparse
import json
import logging
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import requests  # type: ignore
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_similarity

from lib.image_utils import scan_directory_for_images
from lib.metadata import read_xmp_tags, write_xmp_tags

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Deduplicator
# ---------------------------------------------------------------------------

class EmbeddingTagDeduplicator:
    """Deduplicate image tags using text-embedding semantic similarity."""

    def __init__(
        self,
        embedding_api_url: str = "http://localhost:1234",
        embedding_model: str = "text-embedding-nomic-embed-text-v1.5",
        similarity_threshold: float = 0.2,
        min_cluster_size: int = 2,
        batch_size: int = 100,
    ):
        """Initialise the deduplicator.

        Args:
            embedding_api_url: Base URL of the embedding API server.
            embedding_model: Embedding model identifier.
            similarity_threshold: Cosine similarity threshold for grouping
                tags (0.0–1.0). Higher values require more similarity.
            min_cluster_size: Minimum tags needed to form a cluster.
            batch_size: Tags per embedding API request.
        """
        self.embedding_api_url = embedding_api_url
        self.embedding_model = embedding_model
        self.similarity_threshold = similarity_threshold
        self.min_cluster_size = min_cluster_size
        self.batch_size = batch_size
        self.embedding_cache: Dict[str, np.ndarray] = {}

        logger.info(
            f"Initialized deduplicator "
            f"(threshold={similarity_threshold})"
        )

    # ------------------------------------------------------------------
    # Embedding helpers
    # ------------------------------------------------------------------

    def get_embeddings(self, texts: List[str]) -> List[np.ndarray]:
        """Return embedding vectors for *texts*, using a local cache.

        Args:
            texts: Strings to embed.

        Returns:
            List of numpy arrays in the same order as *texts*.
        """
        cached: List[Tuple[int, np.ndarray]] = []
        uncached_texts: List[str] = []
        uncached_indices: List[int] = []

        for i, text in enumerate(texts):
            if text in self.embedding_cache:
                cached.append((i, self.embedding_cache[text]))
            else:
                uncached_texts.append(text)
                uncached_indices.append(i)

        new: List[Tuple[int, np.ndarray]] = []
        if uncached_texts:
            logger.debug(
                f"Requesting embeddings for {len(uncached_texts)} texts"
            )
            url = f"{self.embedding_api_url}/v1/embeddings"
            response = requests.post(
                url,
                json={
                    "model": self.embedding_model,
                    "input": uncached_texts,
                },
                timeout=60,
            )
            response.raise_for_status()

            for j, item in enumerate(response.json()["data"]):
                emb = np.array(item["embedding"])
                if len(emb) == 0 or np.any(np.isnan(emb)) or np.any(np.isinf(emb)):
                    raise ValueError(
                        f"Invalid embedding for '{uncached_texts[j]}'"
                    )
                self.embedding_cache[uncached_texts[j]] = emb
                new.append((uncached_indices[j], emb))

        combined = cached + new
        combined.sort(key=lambda x: x[0])
        return [emb for _, emb in combined]

    # ------------------------------------------------------------------
    # Clustering
    # ------------------------------------------------------------------

    @staticmethod
    def _similarity_matrix(embeddings: List[np.ndarray]) -> np.ndarray:
        """Compute a cosine-similarity matrix from embedding vectors."""
        mat = np.vstack(embeddings)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        zero_mask = norms.flatten() == 0
        if np.any(zero_mask):
            for idx in np.where(zero_mask)[0]:
                mat[idx] = np.random.normal(0, 1e-8, mat.shape[1])
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
        normed = mat / norms
        sim = cosine_similarity(normed)
        return np.clip(sim, -1.0, 1.0)

    def find_clusters(
        self,
        tags: List[str],
        embeddings: List[np.ndarray],
    ) -> List[List[int]]:
        """Find tag clusters via DBSCAN on cosine distance.

        Args:
            tags: Tag strings.
            embeddings: Corresponding embedding vectors.

        Returns:
            List of clusters (each a list of tag indices).
        """
        if len(tags) < self.min_cluster_size:
            return []

        sim = self._similarity_matrix(embeddings)
        dist = 1 - sim
        if np.any(dist < 0) or np.any(np.isnan(dist)):
            raise ValueError("Invalid distance matrix")

        eps = 1 - self.similarity_threshold
        labels = DBSCAN(
            eps=eps,
            min_samples=self.min_cluster_size,
            metric="precomputed",
        ).fit_predict(dist)

        buckets: Dict[int, List[int]] = defaultdict(list)
        for idx, label in enumerate(labels):
            if label != -1:
                buckets[label].append(idx)

        clusters = [
            c for c in buckets.values() if len(c) >= self.min_cluster_size
        ]
        logger.info(f"Found {len(clusters)} clusters from {len(tags)} tags")
        return clusters

    # ------------------------------------------------------------------
    # Representative selection
    # ------------------------------------------------------------------

    @staticmethod
    def _select_representative(
        indices: List[int],
        tags: List[str],
        freqs: Dict[str, int],
    ) -> str:
        """Pick the best representative tag from a cluster.

        Priority: highest frequency → shortest → alphabetically first.
        """
        cluster_tags = [tags[i] for i in indices]
        cluster_tags.sort(key=lambda t: (-freqs.get(t, 0), len(t), t.lower()))
        return cluster_tags[0]

    # ------------------------------------------------------------------
    # Mapping
    # ------------------------------------------------------------------

    def create_tag_mapping(
        self,
        tags: List[str],
        freqs: Dict[str, int],
    ) -> Dict[str, str]:
        """Build old→new tag mapping using embedding similarity.

        Args:
            tags: Unique tag strings.
            freqs: Tag → occurrence count.

        Returns:
            Dict mapping tags that should be replaced to their
            representative tag.
        """
        if not tags:
            return {}

        logger.info(f"Creating tag mapping for {len(tags)} unique tags")

        all_embs: List[np.ndarray] = []
        for i in range(0, len(tags), self.batch_size):
            batch = tags[i : i + self.batch_size]
            all_embs.extend(self.get_embeddings(batch))

        clusters = self.find_clusters(tags, all_embs)

        mapping: Dict[str, str] = {}
        for cluster in clusters:
            rep = self._select_representative(cluster, tags, freqs)
            for idx in cluster:
                old = tags[idx]
                if old != rep:
                    mapping[old] = rep

        logger.info(
            f"Mapping: {len(mapping)} tags → {len(clusters)} clusters"
        )
        return mapping

    # ------------------------------------------------------------------
    # Tag collection
    # ------------------------------------------------------------------

    def collect_all_tags(
        self,
        input_dir: Path,
    ) -> Tuple[Dict[str, Set[str]], Dict[str, int]]:
        """Collect every XMP Subject tag from all images.

        Args:
            input_dir: Root directory to scan.

        Returns:
            Tuple of (tag→set_of_file_paths, tag→frequency).
        """
        image_files = scan_directory_for_images(input_dir)
        if not image_files:
            return {}, {}

        tag_to_files: Dict[str, Set[str]] = defaultdict(set)
        counter: Counter[str] = Counter()

        for img in image_files:
            try:
                tags = read_xmp_tags(img)
                for tag in tags:
                    tag_to_files[tag].add(str(img))
                    counter[tag] += 1
            except Exception as e:
                logger.error(f"Error reading tags from {img}: {e}")

        logger.info(
            f"Collected {len(counter)} unique tags "
            f"from {len(image_files)} images"
        )
        return dict(tag_to_files), dict(counter)

    # ------------------------------------------------------------------
    # Apply changes
    # ------------------------------------------------------------------

    def apply_tag_changes(
        self,
        tag_mapping: Dict[str, str],
        tag_to_files: Dict[str, Set[str]],
    ) -> Dict[str, int]:
        """Rewrite XMP tags on all affected images.

        Args:
            tag_mapping: old_tag → new_tag mapping.
            tag_to_files: tag → set of file path strings.

        Returns:
            Dict with ``files_updated``, ``files_failed``,
            ``total_files_processed``.
        """
        files_to_update: Set[str] = set()
        for old_tag in tag_mapping:
            files_to_update.update(tag_to_files.get(old_tag, set()))

        logger.info(f"Updating {len(files_to_update)} files")

        updated = 0
        failed = 0

        for fp_str in files_to_update:
            fp = Path(fp_str)
            if not fp.exists():
                logger.warning(f"File missing: {fp}")
                failed += 1
                continue

            try:
                current = read_xmp_tags(fp)
                if not current:
                    continue

                new_tags: List[str] = []
                seen: Set[str] = set()
                changed = False
                for tag in current:
                    replacement = tag_mapping.get(tag, tag)
                    if replacement != tag:
                        changed = True
                    if replacement not in seen:
                        new_tags.append(replacement)
                        seen.add(replacement)

                if changed:
                    if write_xmp_tags(fp, new_tags):
                        updated += 1
                    else:
                        failed += 1
            except Exception as e:
                logger.error(f"Error updating {fp}: {e}")
                failed += 1

        return {
            "files_updated": updated,
            "files_failed": failed,
            "total_files_processed": len(files_to_update),
        }

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def save_report(
        self,
        output_path: Path,
        tag_mapping: Dict[str, str],
        tag_to_files: Dict[str, Set[str]],
        freqs: Dict[str, int],
        results: Dict[str, int],
    ) -> None:
        """Write a JSON report of the deduplication run.

        Args:
            output_path: File path for the report.
            tag_mapping: old → new mapping.
            tag_to_files: tag → file set.
            freqs: tag → frequency.
            results: Processing result counters.
        """
        clusters_info: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for old, new in tag_mapping.items():
            clusters_info[new].append({
                "old_tag": old,
                "frequency": freqs.get(old, 0),
                "files_affected": len(tag_to_files.get(old, set())),
            })

        report = {
            "configuration": {
                "embedding_model": self.embedding_model,
                "similarity_threshold": self.similarity_threshold,
                "min_cluster_size": self.min_cluster_size,
                "batch_size": self.batch_size,
            },
            "tag_mapping": tag_mapping,
            "clusters": {
                rep: {
                    "representative_tag": rep,
                    "merged_tags": info,
                    "total_frequency": sum(i["frequency"] for i in info),
                    "total_files_affected": sum(
                        i["files_affected"] for i in info
                    ),
                }
                for rep, info in clusters_info.items()
            },
            "results": results,
            "summary": {
                "total_unique_tags_before": len(freqs),
                "total_tags_merged": len(tag_mapping),
                "total_clusters_created": len(clusters_info),
                "total_files_affected": results.get(
                    "total_files_processed", 0
                ),
                "files_updated_successfully": results.get(
                    "files_updated", 0
                ),
                "files_failed": results.get("files_failed", 0),
                "embedding_cache_size": len(self.embedding_cache),
            },
        }

        try:
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(
                    report, f, indent=2, ensure_ascii=False, default=str
                )
            logger.info(f"Report saved to {output_path}")
        except Exception as e:
            logger.error(f"Failed to save report: {e}")

    # ------------------------------------------------------------------
    # Main workflow
    # ------------------------------------------------------------------

    def run(self, input_dir: Path, dry_run: bool = False) -> bool:
        """Execute the full deduplication pipeline.

        Args:
            input_dir: Root image directory.
            dry_run: If True, only report – do not modify files.

        Returns:
            True when no failures occurred.
        """
        logger.info("Starting embedding-based tag deduplication …")

        tag_to_files, freqs = self.collect_all_tags(input_dir)
        if not freqs:
            logger.warning("No tags found. Nothing to deduplicate.")
            return False

        mapping = self.create_tag_mapping(list(freqs.keys()), freqs)
        if not mapping:
            logger.info("All tags are already unique – nothing to do.")
            return True

        # Log proposed changes
        for old, new in sorted(mapping.items()):
            logger.info(
                f"  '{old}' (freq={freqs.get(old, 0)}) → "
                f"'{new}' (freq={freqs.get(new, 0)}), "
                f"affects {len(tag_to_files.get(old, set()))} files"
            )

        if dry_run:
            logger.info("Dry-run mode – no files modified.")
            report_path = input_dir / "tag_deduplication_report_dryrun.json"
            dummy = {
                "files_updated": 0,
                "files_failed": 0,
                "total_files_processed": 0,
            }
            self.save_report(
                report_path, mapping, tag_to_files, freqs, dummy
            )
            return True

        results = self.apply_tag_changes(mapping, tag_to_files)

        report_path = input_dir / "tag_deduplication_report_embedding.json"
        self.save_report(report_path, mapping, tag_to_files, freqs, results)

        logger.info("=== Deduplication Complete ===")
        logger.info(f"Tags merged:       {len(mapping)}")
        logger.info(f"Clusters:          {len(set(mapping.values()))}")
        logger.info(f"Files updated:     {results['files_updated']}")
        logger.info(f"Files failed:      {results['files_failed']}")
        logger.info(f"Embeddings cached: {len(self.embedding_cache)}")

        return results["files_failed"] == 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    """Entry point for the tag deduplicator CLI."""
    parser = argparse.ArgumentParser(
        description=(
            "Deduplicate semantically similar image tags using text "
            "embeddings and DBSCAN clustering."
        ),
    )
    parser.add_argument(
        "input_dir",
        help="Directory containing tagged images (scanned recursively).",
    )
    parser.add_argument(
        "--embedding-url",
        default="http://localhost:1234",
        help="Base URL of the embedding API server (default: %(default)s).",
    )
    parser.add_argument(
        "--embedding-model",
        default="text-embedding-nomic-embed-text-v1.5",
        help="Embedding model identifier (default: %(default)s).",
    )
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=0.85,
        help=(
            "Cosine similarity threshold for grouping tags, "
            "range 0.0–1.0 (default: %(default)s)."
        ),
    )
    parser.add_argument(
        "--min-cluster-size",
        type=int,
        default=2,
        help=(
            "Minimum number of tags required to form a cluster "
            "(default: %(default)s)."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help=(
            "Number of tags sent per embedding API request "
            "(default: %(default)s)."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report proposed changes without modifying any files.",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable debug-level logging output.",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    deduplicator = EmbeddingTagDeduplicator(
        embedding_api_url=args.embedding_url,
        embedding_model=args.embedding_model,
        similarity_threshold=args.similarity_threshold,
        min_cluster_size=args.min_cluster_size,
        batch_size=args.batch_size,
    )

    input_path = Path(args.input_dir)
    if not input_path.is_dir():
        logger.error(f"Not a valid directory: {input_path}")
        return 1

    try:
        success = deduplicator.run(input_path, dry_run=args.dry_run)
        return 0 if success else 1
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
        return 1
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
