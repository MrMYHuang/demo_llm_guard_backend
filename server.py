import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "demo_llm_guard:app",
        host="0.0.0.0", port=8000, reload=True,
        reload_includes=["server.py", "demo_llm_guard.py"], reload_excludes="*.py")