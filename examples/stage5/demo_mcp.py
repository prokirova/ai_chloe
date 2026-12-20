"""Local example. The stdio transport writes only protocol messages to stdout."""

from mcp.server.fastmcp import FastMCP

server = FastMCP("chloe-demo")


@server.tool()
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


if __name__ == "__main__":
    server.run(transport="stdio")
