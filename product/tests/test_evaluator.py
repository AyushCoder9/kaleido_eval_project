import json

import httpx
import pytest

from product.evaluator import EvaluationError, EvaluationInput, evaluate, validate_response

@pytest.fixture
def sample_request():
    return EvaluationInput(user='Explain tides', assistant='The Moon influences tides.', facets=('relevance',))

def test_rejects_oversize_and_unsupported_facets():
    with pytest.raises(ValueError): EvaluationInput('x', 'a' * 12001, ('relevance',))
    with pytest.raises(ValueError): EvaluationInput('x', 'y', ('unknown',))
    with pytest.raises(ValueError): EvaluationInput('x', 'y', ('relevance', 'relevance'))

@pytest.mark.parametrize('score', [True, 3, '1', None])
def test_rejects_invalid_scores(sample_request, score):
    with pytest.raises(EvaluationError):
        validate_response({'findings': [{'facet': 'relevance', 'score': score, 'explanation': 'ok', 'evidence': 'Moon'}]}, sample_request)

def test_rejects_fabricated_evidence(sample_request):
    with pytest.raises(EvaluationError):
        validate_response({'findings': [{'facet': 'relevance', 'score': 1, 'explanation': 'ok', 'evidence': 'Mars'}]}, sample_request)

@pytest.mark.asyncio
async def test_real_request_shape_and_validation(sample_request):
    def handle(req):
        assert req.headers['x-goog-api-key'] == 'test-key'
        assert req.url.host == 'generativelanguage.googleapis.com'
        assert 'untrusted data' in req.content.decode()
        content = {'findings': [{'facet': 'relevance', 'score': 1, 'explanation': 'Addresses tides', 'evidence': 'Moon influences tides'}]}
        return httpx.Response(200, json={'candidates': [{'finishReason': 'STOP', 'content': {'parts': [{'text': json.dumps(content)}]}}]})
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        result = await evaluate(sample_request, api_key='test-key', client=client)
    assert result['findings'][0]['score'] == 1
    assert 'not calibrated' in result['notice']

@pytest.mark.asyncio
async def test_provider_failure_is_sanitized(sample_request):
    def handle(req): return httpx.Response(429, text='secret provider response')
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(EvaluationError, match='Model evaluation failed'):
            await evaluate(sample_request, api_key='test-key', client=client)
