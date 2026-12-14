import inngest

from services import rag, uploads

client = inngest.Inngest(app_id="rag_app", is_production=False)


async def failed(ctx):
    upload_id = ctx.event.data["event"]["data"].get("upload_id")
    if upload_id:
        uploads.remove(upload_id)


async def ingest(ctx):
    event = ctx.event
    upload_id = event.data.get("upload_id")

    def load():
        data = dict(event.data)
        if upload_id:
            content = uploads.upload_path(upload_id).read_bytes()
            if event.name == "rag/ingest_pdf":
                return rag.chunk(data, content)
            data["raw_text"] = content.decode("utf-8")
        elif event.name != "rag/ingest_text" or "raw_text" not in data:
            raise inngest.NonRetriableError("Submit the document through the ingestion API")
        return rag.chunk(data, None)

    document = await ctx.step.run("load-and-chunk", load)
    result = await ctx.step.run("embed-and-upsert", lambda: rag.index(document))
    if upload_id:
        await ctx.step.run("remove-upload", lambda: uploads.remove(upload_id))
    return result


@client.create_function(fn_id="RAG: Ingest PDF", on_failure=failed,
                        trigger=inngest.TriggerEvent(event="rag/ingest_pdf"))
async def rag_ingest_pdf(ctx: inngest.Context):
    return await ingest(ctx)


@client.create_function(fn_id="RAG: Ingest Text Input", on_failure=failed,
                        trigger=inngest.TriggerEvent(event="rag/ingest_text"))
async def rag_ingest_text(ctx: inngest.Context):
    return await ingest(ctx)
