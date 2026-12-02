import mongoose from 'mongoose';
import { TranscriptChunkModel } from '../models/transcript-chunk.model';
import { generateEmbedding } from './embeddings.service';

export interface SearchResult {
  text: string;
  start: number;
  end: number;
  score: number;
}

/**
 * Primary search path: uses MongoDB Atlas $vectorSearch for semantic similarity.
 * Requires the `transcript_vector_index` Atlas Search index to be configured.
 */
async function vectorSearch(
  videoId: string,
  query: string,
  limit: number
): Promise<SearchResult[]> {
  const queryEmbedding = await generateEmbedding(query);

  const results = await TranscriptChunkModel.aggregate([
    {
      $vectorSearch: {
        index: 'transcript_vector_index',
        path: 'embedding',
        queryVector: queryEmbedding,
        // numCandidates should be meaningfully larger than limit —
        // it's the size of the approximate-nearest-neighbor candidate
        // pool the algorithm considers before returning the top `limit`.
        numCandidates: 100,
        limit,
        filter: { video: new mongoose.Types.ObjectId(videoId) },
      },
    },
    {
      $project: {
        _id: 0,
        text: 1,
        start: 1,
        end: 1,
        // vectorSearchScore is a normalized similarity score Atlas
        // computes for you — higher means more relevant.
        score: { $meta: 'vectorSearchScore' },
      },
    },
  ]);

  return results as SearchResult[];
}

/**
 * Fallback search path: uses case-insensitive regex matching on chunk text.
 * Activates automatically when the Atlas vector index is unavailable.
 */
async function textFallbackSearch(
  videoId: string,
  query: string,
  limit: number
): Promise<SearchResult[]> {
  // Escape regex special characters in the user query
  const escapedQuery = query.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

  const chunks = await TranscriptChunkModel.find(
    {
      video: new mongoose.Types.ObjectId(videoId),
      text: { $regex: escapedQuery, $options: 'i' },
    },
    { _id: 0, text: 1, start: 1, end: 1 }
  )
    .sort({ start: 1 })
    .limit(limit)
    .lean();

  // Assign a simple relevance score based on how many times the query
  // appears in each chunk (normalized to 0-1 range for UI consistency).
  return chunks.map((chunk) => {
    const matches = (chunk.text.match(new RegExp(escapedQuery, 'gi')) || []).length;
    return {
      text: chunk.text,
      start: chunk.start,
      end: chunk.end,
      score: Math.min(matches * 0.25, 1),
    };
  });
}

export async function searchVideoTranscript(
  videoId: string,
  query: string,
  limit = 5
): Promise<SearchResult[]> {
  try {
    const results = await vectorSearch(videoId, query, limit);
    // $vectorSearch can succeed but return empty results when the
    // Atlas index exists but hasn't built, or the filter doesn't match —
    // fall back to text search so users still get results.
    if (results.length > 0) {
      return results;
    }
    console.warn('[search] Vector search returned empty, falling back to text search');
  } catch (err: any) {
    console.warn(
      `[search] Vector search failed (${err.message}), falling back to text search`
    );
  }
  return textFallbackSearch(videoId, query, limit);
}