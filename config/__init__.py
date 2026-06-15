"""
config package — compile-time constants and default values.

Separating defaults from runtime config loading (src/config.py) keeps this
package importable without any external dependencies, which makes it easy to
reference from tests and from the Dockerfile layer cache without pulling in
the full application.
"""
