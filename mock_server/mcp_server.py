"""MCP adapter exposing the same registry and SQLite-backed execution layer."""
from mock_server import db
from mock_server.registry import registry

try:
    from mcp.server.fastmcp import FastMCP
    mcp=FastMCP('apexcloud-devops-testbed')
    for _name,_desc,_model in registry.specs:
        def _make(name):
            def tool(**arguments):
                return registry.execute(name,arguments)
            tool.__name__=name; tool.__doc__=registry.by_name[name][1]; return tool
        mcp.tool()(_make(_name))
    @mcp.tool()
    def reset_database() -> dict:
        """Reset the shared SQLite database from seed_data.json."""
        db.reset(); return {'ok':True,'records':len(db.all_records())}
except ImportError:
    class _Fallback:
        def __init__(self): self.tools={n:(d,m) for n,d,m in registry.specs}
        def run(self,*a,**k): raise RuntimeError('Install mcp to run the MCP transport')
    mcp=_Fallback()
if __name__=='__main__':
    # FastMCP supports stdio by default; HTTP deployments can invoke mcp.run(transport='streamable-http').
    mcp.run()
