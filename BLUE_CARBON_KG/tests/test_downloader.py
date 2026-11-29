"""Tests for open-access resolution, PDF download validation, and checksums."""
from unittest.mock import MagicMock, patch

from config.database import DownloadStatus, Publication, get_session
from downloader.download_validator import compute_checksum, validate_all_downloads, validate_pdf
from downloader.oa_resolver import OAResolver
from downloader.pdf_downloader import PDFDownloader


def test_validate_pdf_and_checksum(sample_pdf, tmp_path):
    res = validate_pdf(sample_pdf)
    assert res["valid"] is True
    assert res["page_count"] == 2
    assert res["file_size"] > 1024

    checksum = compute_checksum(sample_pdf)
    assert len(checksum) == 64

    bad_file = tmp_path / "not_a_pdf.pdf"
    bad_file.write_bytes(b"<html>not a pdf</html>" * 100)
    bad_res = validate_pdf(str(bad_file))
    assert bad_res["valid"] is False


def test_pdf_downloader_resume_and_skip(tmp_db_url, tmp_path, sample_pdf):
    pdf_bytes = open(sample_pdf, "rb").read()
    with get_session(tmp_db_url) as session:
        pub = Publication(
            doi="10.1234/dl.test.1",
            title="Test Download Paper",
            open_access=True,
            source_url="https://example.org/dl.pdf",
            download_status=DownloadStatus.pending,
        )
        session.add(pub)

    dl = PDFDownloader({"download": {"min_pdf_size": 100}}, tmp_db_url)
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.headers = {"Content-Type": "application/pdf", "content-length": str(len(pdf_bytes))}
    mock_resp.iter_content.return_value = [pdf_bytes]

    with patch.object(dl.resolver, "resolve", return_value={"url": "https://example.org/dl.pdf", "source": "openalex_best_oa", "license": "cc-by", "is_oa": True}):
        with patch.object(dl.session, "get", return_value=mock_resp):
            stats = dl.download_batch(output_dir=str(tmp_path / "raw_papers"), resume=True)
            assert stats["downloaded"] == 1
            assert stats["failed"] == 0

    # Resume should skip already downloaded item
    stats2 = dl.download_batch(output_dir=str(tmp_path / "raw_papers"), resume=True)
    assert stats2["attempted"] == 0

    val_stats = validate_all_downloads(tmp_db_url, str(tmp_path))
    assert val_stats["valid"] == 1


def test_oa_resolver_prefers_openalex_then_unpaywall():
    resolver = OAResolver(email="test@example.org")
    with patch.object(resolver, "_try_openalex_locations", return_value={"url": "https://oa.org/1.pdf", "source": "openalex_best_oa", "license": "cc-by", "is_oa": True}):
        res = resolver.resolve("10.1234/abc")
        assert res["source"] == "openalex_best_oa"
        assert res["url"] == "https://oa.org/1.pdf"
