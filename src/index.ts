const PORT = 8500
const WEIGHTS_DIR = path.join(import.meta.dirname, '../weights/')

process.on('uncaughtException', error => console.error('Uncaught exception', error))

// import '@tensorflow/tfjs-node';

import * as canvas from 'canvas'
import * as faceapi from 'face-api.js'
import { existsSync } from 'node:fs'
import fs from 'fs/promises'

const { Canvas, Image, ImageData } = canvas
// @ts-ignore
faceapi.env.monkeyPatch({ Canvas, Image, ImageData })

import path from 'path'


// console.log(faceapi.nets)

const compare = async (cameraImagePath: string, passportImagePath: string) => {
	const portraitFromCamera = (await canvas.loadImage(
		cameraImagePath
	)) as unknown as HTMLImageElement
	const portraitFromPassport = (await canvas.loadImage(
		passportImagePath
	)) as unknown as HTMLImageElement

	const resultCamera = await faceapi
		.detectSingleFace(portraitFromCamera)
		.withFaceLandmarks()
		.withFaceDescriptor()
	const resultPassport = await faceapi
		.detectSingleFace(portraitFromPassport)
		.withFaceLandmarks()
		.withFaceDescriptor()

	const faceMatcher = new faceapi.FaceMatcher(resultCamera)
	const match = faceMatcher.matchDescriptor(resultPassport!.descriptor)
	console.log(match)

	const labels = faceMatcher.labeledDescriptors
		.map(ld => ld.label)
	const refDrawBox = new faceapi.draw.DrawBox(
		resultCamera!.detection.box,
		{ label: labels[0] }
	)
	const outRef = faceapi.createCanvasFromMedia(portraitFromCamera)
	refDrawBox.draw(outRef)

	await fs.writeFile(
		path.join(import.meta.dirname, 'debug.jpg'),
		(outRef as any).toBuffer('image/jpeg')
	)

	return match
}


async function main() {
	try {
		console.log('Loading face-api models...')
		await faceapi.nets.ssdMobilenetv1.loadFromDisk(WEIGHTS_DIR)
		await faceapi.nets.faceLandmark68Net.loadFromDisk(WEIGHTS_DIR)
		await faceapi.nets.faceRecognitionNet.loadFromDisk(WEIGHTS_DIR)
		console.log('Models loaded successfully!')

		const express = await import('express')
		const app = express.default()

		app.use(express.json())

		app.post('/compare', async (req, res) => {
			const { camera_image, passport_image, model, threshold } = req.body;

			// if (!image1_path || !image2_path || !model || !threshold) {
			// 	return res.status(400).json({ error: 'Missing required parameters' });
			// }

			// if (!existsSync(image1_path) || !existsSync(image2_path)) {
			// 	return res.status(404).json(
			// 		{ error: 'One or both image files not found' }
			// 	);
			// }

			// const matchResult = await compare(camera_image, passport_image)

			// STUB
			const result = {
				similarity_score: 0.82,
				is_match: 0.82 > threshold,
				processed_model: model
			};

			res.json(result);
			// res.json(matchResult);
		})

		app.listen(PORT, () => {
			console.log(`Server is running at http://localhost:${PORT}`)
		})
	} catch (error) {
		console.error('Failed to start the server:', error);
		process.exit(1);
	}
}

main().catch(err => {
	console.error('An unhandled error occurred during server startup:', err);
	process.exit(1);
});
