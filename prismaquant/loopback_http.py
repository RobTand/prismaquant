"""Direct HTTP transport for release checks in the server namespace."""
from functools import partial
from http.client import HTTPConnection, HTTPSConnection
from ipaddress import ip_address
import socket
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPHandler, HTTPRedirectHandler, HTTPSHandler, ProxyHandler, build_opener


def _loopback_addresses(host):
    if host == "localhost":
        return ("::1", "127.0.0.1")
    address = ip_address(host)
    if not (getattr(address, "ipv4_mapped", None) or address).is_loopback:
        raise ValueError("release checks require a loopback URL")
    return (str(address),)


def _dial_loopback(destination, timeout, source_address):
    host, port = destination
    for address in _loopback_addresses(host.lower()):
        try:
            return socket.create_connection((address, port), timeout, source_address)
        except OSError as exc:
            last_error = exc
    raise last_error


def _loopback_http_connection(connection_type, *args, **kwargs):
    connection = connection_type(*args, **kwargs)
    connection._create_connection = _dial_loopback
    return connection


class _LoopbackHTTPHandler(HTTPHandler, HTTPSHandler):
    def http_open(self, request):
        return self.do_open(partial(_loopback_http_connection, HTTPConnection), request)

    def https_open(self, request):
        return self.do_open(partial(_loopback_http_connection, HTTPSConnection), request, context=self._context)


class _RejectReleaseRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise HTTPError(req.full_url, code, "release check refused an HTTP redirect", headers, fp)


def open_direct_loopback(request, *, timeout):
    """Open a release request with no proxy, redirect, or external address."""
    url = urlsplit(request if isinstance(request, str) else request.full_url)
    if url.scheme not in {"http", "https"} or not url.hostname or url.username is not None:
        raise ValueError("release checks require a loopback HTTP(S) URL")
    _loopback_addresses(url.hostname)
    return build_opener(ProxyHandler({}), _LoopbackHTTPHandler(), _RejectReleaseRedirects()).open(
        request, timeout=timeout,
    )
